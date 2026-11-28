"""Why does reweighting close so little of the gap? Separate the candidate causes on the same
random sub-runs (CPU only; reference = types seen in the full 1600-slot run, as in budget_curves.py).

  z4            current Z (4 content scores), 3-class softmax, IPW             (the method now)
  oracle_soft   Z = log(1 + count in the held-out calls), same softmax, IPW      (informative Z, same fit)
  oracle_strat  same oracle, bins of held-out count, Chapman inside each bin     (informative Z, stable fit)
  lp            Z = Qwen log-prob of the text (per token, total), softmax, IPW
  z4lp          Z = 4 scores + the two log-prob features
  lp_strat      quintiles of per-token log-prob, Chapman inside each bin
  true_pi       IPW with the exact inclusion probability of each type in a sub-run drawn from the
                full run (hypergeometric per stream, from the type's counts): unbiased for N_ref
The held-out count is a frequency signal from calls outside the two lists, so it is an
upper-bound diagnostic, not a usable method. Log-prob features of a type are averaged over the
type's items inside the two lists only (no information from held-out calls).
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATS = ["familiarity", "specialization", "combination", "specificity"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--out", default="data/pooled/diagnose_pi.json")
a = ap.parse_args()
D = Path(a.data)
rng = np.random.default_rng(5)
METHODS = ["z4", "oracle_soft", "oracle_strat", "lp", "z4lp", "lp_strat", "true_pi"]


def lchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def incl_prob(Ks, nfull, n):
    """P(type seen in a sub-run of n of nfull calls per stream), Ks: [T, streams] call counts."""
    lmiss = np.where(nfull - Ks >= n, lchoose(nfull - Ks, n) - lchoose(nfull, n), -np.inf)
    return 1 - np.exp(lmiss.sum(1))


def chap(R1, R2):
    return (R1.sum() + 1) * (R2.sum() + 1) / ((R1 * R2).sum() + 1) - 1


def ipw(RA, RB, X, O):
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    if len(np.unique(y)) < 3:
        return None
    u = LogisticRegression(C=1.0, max_iter=3000).fit(X[O], y).predict_proba(X[O])
    return float(((u[:, 0] + u[:, 2]) * (u[:, 1] + u[:, 2]) / u[:, 2]).sum())


def strat(RA, RB, g, O):
    return float(sum(chap(RA[O & (g == k)], RB[O & (g == k)]) for k in np.unique(g[O])))


def std(x, m):
    return (x - x[m].mean()) / (x[m].std() + 1e-9)


res = []
for q in a.qs.split(","):
    items = [json.loads(l) for l in open(D / f"{q}_items.jsonl")]
    lpf = D / f"{q}_logprob.jsonl"
    LP = {r["item"]: r for r in map(json.loads, open(lpf))} if lpf.exists() else {}
    for tag in ("_thr12", "_thr08"):
        rows = [json.loads(l) for l in open(D / f"{q}_types{tag}.jsonl")]
        feat = {r["type_id"]: r for r in map(json.loads, open(D / f"{q}_features{tag}.jsonl"))}
        T = len(feat)
        Z4 = np.array([[(feat[t][k] - 3) / 2 for k in FEATS] for t in range(T)])
        for model in ("qwen3-4b", "gpt-5.4"):
            nfull = 400
            it = [i for i, r in enumerate(rows) if r.get("model") == model and int(r.get("batch_size", 1)) == 1
                  and r["valid"]]
            ty = np.array([rows[i]["type_id"] for i in it])
            st = np.array([rows[i]["stream"] for i in it])
            ci = np.array([rows[i]["call_index"] for i in it])
            has_lp = all(i in LP for i in it)
            if has_lp:
                lps = np.array([LP[i]["lp_sum"] for i in it]); ntk = np.array([LP[i]["n_tok"] for i in it])
                lpt = lps / ntk
            full = np.bincount(ty, minlength=T)
            ref = full > 0
            Ks = np.stack([np.bincount(ty[st == s_], minlength=T) for s_ in ("A1", "A2", "B1", "B2")], 1)
            Nref = int(ref.sum())
            if has_lp:        # type-level log-prob over all its items: diagnostic only
                cnt = np.maximum(full, 1)
                lpt_full = np.bincount(ty, lpt, T) / cnt
                rho = float(spearmanr(lpt_full[ref], np.log(full[ref])).statistic)
                rho_sum = float(spearmanr((np.bincount(ty, lps, T) / cnt)[ref], np.log(full[ref])).statistic)
            for B in (100, 200, 400, 800, 1600):
                n = B // 4
                pi_true = incl_prob(Ks, nfull, n)
                acc = {k: [] for k in ["obs", "chapman"] + METHODS + ["auc_lp", "auc_z4"]}
                for _ in range(a.reps if B < 1600 else 1):
                    sel = np.zeros(len(it), bool)
                    side = np.zeros(len(it), int)
                    for s in ("A1", "A2", "B1", "B2"):
                        pick = rng.choice(nfull, n, replace=False)
                        m = (st == s) & np.isin(ci, pick)
                        sel |= m
                        side[m] = 1 if s[0] == "A" else 2
                    RA = np.zeros(T, int); RB = np.zeros(T, int)
                    RA[ty[sel & (side == 1)]] = 1; RB[ty[sel & (side == 2)]] = 1
                    O = (RA + RB) > 0
                    held = full - np.bincount(ty[sel], minlength=T)
                    e = {"obs": O.sum(), "chapman": chap(RA, RB), "z4": ipw(RA, RB, Z4, O),
                         "true_pi": float((1 / pi_true[O]).sum())}
                    Zo = std(np.log1p(held), ref)[:, None]
                    e["oracle_soft"] = ipw(RA, RB, Zo, O)
                    e["oracle_strat"] = strat(RA, RB, np.digitize(held, [1, 2, 4, 8]), O)
                    if has_lp:
                        c = np.maximum(np.bincount(ty[sel], minlength=T), 1)
                        tl = np.bincount(ty[sel], lpt[sel], T) / c
                        ts = np.bincount(ty[sel], lps[sel], T) / c
                        Xl = np.c_[std(tl, O), std(ts, O)]
                        e["lp"] = ipw(RA, RB, Xl, O)
                        e["z4lp"] = ipw(RA, RB, np.c_[Z4, Xl], O)
                        qs_ = np.quantile(tl[O], [.2, .4, .6, .8])
                        e["lp_strat"] = strat(RA, RB, np.digitize(tl, qs_), O)
                        miss = ref & ~O
                        if miss.any():   # does full-run per-token log-prob separate missed types?
                            e["auc_lp"] = roc_auc_score(miss[ref], -lpt_full[ref])
                    for k, v in e.items():
                        if v is not None:
                            acc[k].append(float(v))
                obs = np.mean(acc["obs"]); gap = Nref - obs
                r = {"q": q, "mapping": tag, "model": model, "B": B, "N_ref": Nref, "obs": obs}
                for k in ["chapman"] + METHODS:
                    if acc[k]:
                        r[k] = float(np.mean(acc[k])); r[k + "_n"] = len(acc[k])
                        r[k + "_gap"] = (r[k] - obs) / gap if gap > 0.5 else None
                        r[k + "_sd"] = float(np.std(acc[k])); r[k + "_med"] = float(np.median(acc[k]))
                        r[k + "_q10"], r[k + "_q90"] = map(float, np.quantile(acc[k], [.1, .9]))
                        r[k + "_med_gap"] = (r[k + "_med"] - obs) / gap if gap > 0.5 else None
                if acc["auc_lp"]:
                    r["auc_lp"] = float(np.mean(acc["auc_lp"]))
                if has_lp:
                    r["spearman_lp_tok_vs_logcount"] = rho; r["spearman_lp_sum_vs_logcount"] = rho_sum
                res.append(r)
            print(q, tag, model, "lp" if has_lp else "no lp", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
