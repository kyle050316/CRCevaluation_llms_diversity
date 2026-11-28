"""Estimate-vs-budget on the large Qwen pool (data/qwen_big, M = 8000 i.i.d. calls per question).

Reference: N_ref = types seen in all M calls. A sub-run of budget B draws B/2 calls for list A and B/2
for list B, each an independent draw WITH replacement from the pool (a call gives type t with
probability K_t / M), so the two lists are independent given the type, as fresh calls are. (Drawing
without replacement made them negatively dependent: a type seen once in the pool could never be in both
lists. Those results are kept as diagnose_pi_{q}_without_replacement.json.) No estimator sees the pool
counts except true_pi = exact probability of being seen, 1 - (1 - K_t/M)^B.
Default Z blocks (--blocks): lp_lme and mode_sim; "all" = both together.

Feature blocks (type level; none uses capture counts):
  fixed per type (from the type's leader text)
    z4        4 content scores (Qwen ratings)
    verbal    log(1 + n), Qwen's answer to "in how many of 100 answers would you give this idea"
    mcpref    log P(Qwen picks this idea among 8 options: it + 7 fixed random anchors), 2 orders averaged
  from the type's items inside A u B (averaged, so they do not grow with the number of items)
    lp_full   Qwen log-prob of the whole response (per token, total)
    lp_title  Qwen log-prob of the idea-defining prefix (per token, total)
    lp_lme    log of the mean probability of the prefix (log-mean-exp of the total)
    emb_pc    5 principal components of the type centroid (PCA on the observed centroids)
    mode_sim  cosine of the type centroid to Qwen's greedy answer and to its nearest high-probability
              "mode" answer (greedy completions of the 8 most likely first title tokens)
Estimators
  obs, chapman, true_pi (exact inclusion probability from pool counts; unbiased for N_ref)
  fixed_<block>, fixed_all : linear 3-class softmax, C = 1 (as before)
  split_* : repetition counts as Z, made valid by splitting the budget: the B calls are cut into 3
          equal parts; in each rotation one part only supplies counts (Z = log(1 + count of the type in
          that part)) and the other two are lists A and B; the 3 rotation estimates are averaged. The
          counts come from calls independent of A and B, so Z is not a function of the capture pattern.
            split_cnt        softmax (C = 1) on the count
            split_cnt_strat  Chapman inside count bins {0, 1, >=2}, summed
            split_cnt_lme    softmax (C = 1) on the count + core-sentence mean probability
  cvsel : per sub-run, choose among pre-specified models by 5-fold cross-validated log-loss of the
          capture pattern (10 / 01 / 11) of the observed types, refit on all observed types, then IPW.
          Candidates: intercept only; each block alone, C in {0.1, 1, 10}; all blocks, C in
          {0.1, 1, 10}; cubic splines on all blocks, C in {0.1, 1}.
Z information: cross-validated R^2 of log K_i on each block and on all (linear, 5 folds).
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.special import gammaln, logsumexp
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")
FEATS = ["familiarity", "specialization", "combination", "specificity"]


def lchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def labels(RA, RB, O):
    return np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]


def make(kind, C):
    steps = [StandardScaler()] + ([SplineTransformer(n_knots=4, degree=3)] if kind == "spline" else [])
    return make_pipeline(*steps, LogisticRegression(C=C, max_iter=5000))


def ipw_from_proba(u):
    return float(((u[:, 0] + u[:, 2]) * (u[:, 1] + u[:, 2]) / u[:, 2]).sum())


def fit_ipw(X, y, kind="linear", C=1.0):
    if len(np.unique(y)) < 3:
        return None
    if X is None:                                  # intercept only
        u = np.tile(np.bincount(y, minlength=3) / len(y), (len(y), 1))
        return ipw_from_proba(u)
    return ipw_from_proba(make(kind, C).fit(X, y).predict_proba(X))


def cv_logloss(X, y, kind, C):
    counts = np.bincount(y, minlength=3)
    k = int(min(5, counts.min()))
    if k < 2:
        return None
    tot = 0.0
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        if X is None:
            p = np.bincount(y[tr], minlength=3) / len(tr)
            P = np.tile(np.clip(p, 1e-6, 1), (len(te), 1))
        else:
            P = make(kind, C).fit(X[tr], y[tr]).predict_proba(X[te])
        tot += log_loss(y[te], P, labels=[0, 1, 2]) * len(te)
    return tot / len(y)


def cv_r2(X, y):
    p = cross_val_predict(LinearRegression(), X, y, cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load(D, q, tag):
    D = Path(D)
    items = [json.loads(l) for l in open(D / f"{q}_items.jsonl")]
    E_all = np.load(D / f"{q}_emb.npy")
    LPf = ({r["item"]: r for r in map(json.loads, open(D / f"{q}_logprob.jsonl"))}
           if (D / f"{q}_logprob.jsonl").exists() else None)
    LPt = {r["item"]: r for r in map(json.loads, open(D / f"{q}_logprob_title.jsonl"))}
    calls = sorted({(r["stream"], r["call_index"]) for r in items})
    cidx = {c: k for k, c in enumerate(calls)}
    rows = [json.loads(l) for l in open(D / f"{q}_types{tag}.jsonl")]
    T = 1 + max(r["type_id"] for r in rows if r["type_id"] is not None)
    fixed = {}
    ff = D / f"{q}_features{tag}.jsonl"
    if ff.exists():
        feat = {r["type_id"]: r for r in map(json.loads, open(ff))}
        assert len(feat) == T
        fixed["z4"] = np.array([[(feat[t][k] - 3) / 2 for k in FEATS] for t in range(T)])
    vf = D / f"{q}_verbal{tag}.jsonl"
    if vf.exists():
        pv = {r["type_id"]: r["pct"] for r in map(json.loads, open(vf))}
        med = float(np.median([v for v in pv.values() if v is not None]))
        fixed["verbal"] = np.log1p(np.array([pv.get(t) if pv.get(t) is not None else med for t in range(T)],
                                            float))[:, None]
    mf = D / f"{q}_mcpref{tag}.jsonl"
    if mf.exists():
        pm = {r["type_id"]: r["logp"] for r in map(json.loads, open(mf))}
        fixed["mcpref"] = np.array([pm.get(t, np.nan) for t in range(T)], float)[:, None]
        fixed["mcpref"][np.isnan(fixed["mcpref"])] = np.nanmedian(fixed["mcpref"])
    it = [i for i, r in enumerate(rows) if r["valid"] and r["type_id"] is not None]
    d = {"T": T, "M": len(calls), "fixed": fixed,
         "ty": np.array([rows[i]["type_id"] for i in it]),
         "call_of": np.array([cidx[(rows[i]["stream"], rows[i]["call_index"])] for i in it]),
         "item": {"lp_title": np.array([[LPt[i]["lp_sum"] / max(LPt[i]["n_tok"], 1), LPt[i]["lp_sum"]] for i in it])},
         "E": E_all[it]}
    if LPf is not None:
        d["item"]["lp_full"] = np.array([[LPf[i]["lp_sum"] / LPf[i]["n_tok"], LPf[i]["lp_sum"]] for i in it])
    d["call_stream"] = np.array([c[0] for c in calls])
    d["item_of_call"] = np.full(len(calls), -1)
    d["item_of_call"][d["call_of"]] = np.arange(len(it))          # 1 idea per call
    cf = D / f"{q}_logprob_canon.jsonl"
    if cf.exists():
        LPc = {r["item"]: r for r in map(json.loads, open(cf))}
        d["item"]["lp_canon"] = np.array([[LPc[i]["lp_sum"] / max(LPc[i]["n_tok"], 1), LPc[i]["lp_sum"]]
                                          for i in it])
    for nm in ("own", "dommarg"):                  # mechanism-matched canonical log-prob (score_logprob_own.py)
        of = D / f"{q}_logprob_{nm}.jsonl"
        if of.exists():
            LPo = {r["item"]: r for r in map(json.loads, open(of))}
            d["item"][f"lp_{nm}"] = np.array([[LPo[i]["lp_sum"] / max(LPo[i]["n_tok"], 1), LPo[i]["lp_sum"]]
                                              for i in it])
    modes = D / f"{q}_modes_emb.npy"
    if modes.exists():
        Em = np.load(modes)                         # row 0 = greedy answer, rows 1.. = branch modes
        S = d["E"] @ Em.T
        d["item"]["mode_sim_raw"] = np.c_[S[:, 0], S.max(1)]
    return d


def type_feats(d, sel, O):
    """All feature blocks for one sub-run (sel = items inside A u B, O = observed types)."""
    T, ty = d["T"], d["ty"]
    c = np.maximum(np.bincount(ty[sel], minlength=T), 1)

    def tmean(F):
        return np.stack([np.bincount(ty[sel], F[sel, j], T) for j in range(F.shape[1])], 1) / c[:, None]

    B = dict(d["fixed"])
    if "lp_full" in d["item"]:
        B["lp_full"] = tmean(d["item"]["lp_full"])
    B["lp_title"] = tmean(d["item"]["lp_title"])
    lt = d["item"]["lp_title"][:, 1]
    lme = np.full(T, -np.inf)
    np.logaddexp.at(lme, ty[sel], lt[sel])
    B["lp_lme"] = (lme - np.log(c))[:, None]
    B["lp_lme"][~np.isfinite(B["lp_lme"])] = 0.0
    cen = tmean(d["E"])
    npc = min(5, int(O.sum()) - 1)
    Xp = np.zeros((T, 5))
    if npc >= 1:
        Xp[:, :npc] = PCA(npc, random_state=0).fit(cen[O]).transform(cen)
    B["emb_pc"] = Xp
    if "mode_sim_raw" in d["item"]:
        B["mode_sim"] = tmean(d["item"]["mode_sim_raw"])
    if "lp_canon" in d["item"]:                    # log-mean-exp of the canonical sentence's probability
        lc = np.full(T, -np.inf)
        np.logaddexp.at(lc, ty[sel], d["item"]["lp_canon"][sel, 1])
        B["lp_canon"] = (lc - np.log(c))[:, None]
        B["lp_canon"][~np.isfinite(B["lp_canon"])] = 0.0
    for nm in ("lp_own", "lp_dommarg"):            # same log-mean-exp for the mechanism-matched versions
        if nm in d["item"]:
            lo = np.full(T, -np.inf)
            np.logaddexp.at(lo, ty[sel], d["item"][nm][sel, 1])
            B[nm] = (lo - np.log(c))[:, None]
            B[nm][~np.isfinite(B[nm])] = 0.0
    return B




def candidates(blocks):
    cs = [("intercept", None, "linear", None)]
    for b in blocks:
        cs += [(f"{b}_C{C}", [b], "linear", C) for C in (0.1, 1.0, 10.0)]
    cs += [(f"all_C{C}", blocks, "linear", C) for C in (0.1, 1.0, 10.0)]
    cs += [(f"all_spline_C{C}", blocks, "spline", C) for C in (0.1, 1.0)]
    return cs


def chap_arr(RA, RB):
    return (RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1


def lme_feature(d, sel):
    T, ty = d["T"], d["ty"]
    c = np.maximum(np.bincount(ty[sel], minlength=T), 1)
    lme = np.full(T, -np.inf)
    np.logaddexp.at(lme, ty[sel], d["item"]["lp_title"][sel, 1])
    out = lme - np.log(c)
    out[~np.isfinite(out)] = 0.0
    return out[:, None]


def draw_items(rng, d, pool, n):
    """n independent calls from a pool (call indices, drawn WITH replacement): the items they give."""
    it = d["item_of_call"][pool[rng.integers(len(pool), size=n)]]
    return it[it >= 0]


def split_count(d, rng, pools, B):
    """Three-way split of the budget: one part gives counts (Z), the other two are lists A and B.
    Each part is B/3 independent calls (list A's part from pool A, list B's part from pool B)."""
    T, ty = d["T"], d["ty"]
    res = {"split_cnt": [], "split_cnt_strat": [], "split_cnt_lme": []}
    for r in range(3):
        cnt_items = draw_items(rng, d, pools[0], B // 3)
        ia, ib = draw_items(rng, d, pools[0], B // 3), draw_items(rng, d, pools[1], B // 3)
        cnt = np.bincount(ty[cnt_items], minlength=T)
        RA = np.zeros(T, int); RB = np.zeros(T, int)
        RA[ty[ia]] = 1; RB[ty[ib]] = 1
        O = (RA + RB) > 0
        y = labels(RA, RB, O)
        Zc = np.log1p(cnt)[:, None]
        res["split_cnt"].append(fit_ipw(Zc[O], y))
        g = np.digitize(cnt, [1, 2])
        res["split_cnt_strat"].append(float(sum(chap_arr(RA[O & (g == k)], RB[O & (g == k)])
                                                for k in np.unique(g[O]))))
        sel = np.zeros(len(ty), bool); sel[ia] = True; sel[ib] = True
        res["split_cnt_lme"].append(fit_ipw(np.c_[Zc, lme_feature(d, sel)][O], y))
    return {k: (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None)
            for k, v in res.items()}


def run_task(D, q, tag, B, reps, seed, blocks=("lp_lme", "mode_sim"), pools=None, split=False, d=None):
    """Sub-runs of budget B: list A = B/2 independent calls from pools[0], list B = B/2 from pools[1]
    (default: both = the whole pool). Truth = types reachable from the pools; true_pi = exact
    probability of being seen under independent calls."""
    d = d if d is not None else load(D, q, tag)
    T, M, ty = d["T"], d["M"], d["ty"]
    allc = np.arange(M)
    pools = pools if pools is not None else (allc, allc)
    nA = nB = B // 2
    pA = np.bincount(ty[d["item_of_call"][pools[0]][d["item_of_call"][pools[0]] >= 0]], minlength=T) / len(pools[0])
    pB = np.bincount(ty[d["item_of_call"][pools[1]][d["item_of_call"][pools[1]] >= 0]], minlength=T) / len(pools[1])
    ref = (pA + pB) > 0; Nref = int(ref.sum())
    pi_true = 1 - (1 - pA) ** nA * (1 - pB) ** nB
    rng = np.random.default_rng(seed)
    acc, chosen = {}, {}
    blocks = list(blocks)
    for _ in range(reps):
        ia, ib = draw_items(rng, d, pools[0], nA), draw_items(rng, d, pools[1], nB)
        sel = np.zeros(len(ty), bool); sel[ia] = True; sel[ib] = True
        RA = np.zeros(T, int); RB = np.zeros(T, int)
        RA[ty[ia]] = 1; RB[ty[ib]] = 1
        O = (RA + RB) > 0
        y = labels(RA, RB, O)
        Bk = type_feats(d, sel, O)
        e = {"obs": float(O.sum()), "chapman": float((RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1),
             "true_pi": float((1 / pi_true[O]).sum())}
        for b in blocks:
            e[f"fixed_{b}"] = fit_ipw(Bk[b][O], y)
        if len(blocks) > 1:
            e["fixed_all"] = fit_ipw(np.concatenate([Bk[b] for b in blocks], 1)[O], y)
        best, bname = None, "intercept"
        for name, bl, kind, C in candidates(blocks):
            X = None if bl is None else np.concatenate([Bk[b] for b in bl], 1)[O]
            ll = cv_logloss(X, y, kind, C) if len(np.unique(y)) == 3 else None
            if ll is not None and (best is None or ll < best[0]):
                best, bname = (ll, X, kind, C), name
        if best is not None:
            e["cvsel"] = fit_ipw(best[1], y, best[2], best[3] if best[3] else 1.0)
        chosen[bname] = chosen.get(bname, 0) + 1
        if split:
            e.update(split_count(d, rng, pools, B))
        for k, v in e.items():
            if v is not None:
                acc.setdefault(k, []).append(v)
    r = {"q": q, "mapping": tag, "model": "qwen3-4b", "B": B, "M": M, "N_ref": Nref, "cvsel_chosen": chosen,
         "sampling": "independent calls (with replacement from the pool)", "blocks": blocks}
    for k, v in acc.items():
        v = np.array(v)
        r[k] = float(v.mean()); r[k + "_med"] = float(np.median(v)); r[k + "_n"] = len(v)
        r[k + "_q10"], r[k + "_q90"] = map(float, np.quantile(v, [.1, .9]))
    return r


def info_task(D, q, tag):
    d = load(D, q, tag)
    T, ty = d["T"], d["ty"]
    K = np.bincount(ty, minlength=T); ref = K > 0
    sel = np.ones(len(ty), bool)
    Bk = type_feats(d, sel, ref)
    logK = np.log(K[ref])
    R2 = {b: cv_r2(X[ref], logK) for b, X in Bk.items()}
    R2["all"] = cv_r2(np.concatenate([Bk[b] for b in Bk], 1)[ref], logK)
    sp = {f"{b}[{j}]": float(spearmanr(X[ref, j], logK).statistic) for b, X in Bk.items() for j in range(X.shape[1])
          if X[ref, j].std() > 0}
    return {"q": q, "mapping": tag, "N_ref": int(ref.sum()), "M": d["M"], "R2": R2, "spearman": sp}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_big")
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--blocks", default="lp_lme,mode_sim", help="Z blocks for the fixed fits and CV selection")
    ap.add_argument("--split", action="store_true", help="also run the split-sample count Z")
    a = ap.parse_args()
    blocks = a.blocks.split(",")
    D = Path(a.data)
    qs, tags, budgets = a.qs.split(","), a.tags.split(","), list(map(int, a.budgets.split(",")))
    infos = Parallel(n_jobs=a.jobs, backend="multiprocessing")(delayed(info_task)(str(D), q, t) for q in qs for t in tags)
    for x in infos:
        print(x["q"], x["mapping"], "N_ref", x["N_ref"], "CV R2", {k: round(v, 2) for k, v in x["R2"].items()},
              flush=True)
    tasks = [(q, t, B) for q in qs for t in tags for B in budgets]
    res = Parallel(n_jobs=a.jobs, verbose=5, backend="multiprocessing")(delayed(run_task)(str(D), q, t, B, a.reps if B < 3200 else max(a.reps // 2, 10),
                                                                1000 + k, blocks, None, a.split) for k, (q, t, B) in enumerate(tasks))
    for q in qs:
        out = [dict(r, info=next(x for x in infos if x["q"] == q and x["mapping"] == r["mapping"]))
               for r in res if r["q"] == q]
        json.dump(out, open(D / f"diagnose_pi_{q}.json", "w"), indent=1)
    for r in res:
        ref = r["N_ref"]
        keys = ["obs", "chapman"] + [f"fixed_{b}" for b in blocks] + ["fixed_all", "cvsel", "split_cnt",
                                                                        "split_cnt_lme", "true_pi"]
        print(f"{r['q']}{r['mapping']} B={r['B']:5d} " + " ".join(
            f"{k}={r[k] / ref:4.2f}({r[k + '_med'] / ref:4.2f})" for k in keys if k in r) +
              "  chosen: " + ", ".join(f"{k}:{v}" for k, v in sorted(r["cvsel_chosen"].items(), key=lambda x: -x[1])[:3]))
    print("done")
