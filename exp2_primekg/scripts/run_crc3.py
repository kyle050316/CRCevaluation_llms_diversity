"""Three-list CRC for Exp 3 (identification of Dulce Rubio & Kennedy 2024, arXiv 2407.03539).

Capture histories r = (R_A, R_B, R_C) of a true edge; q_r(Z) = P(R = r | Z, observed), fitted as one 7-class
cross-fitted multinomial logistic regression on the observed pool A ∪ B ∪ C (clusters = drugs).

Identifying assumptions (each just-identified, so untestable from observed data):
  2a_AC|B : R_A ⊥ R_C | Z, R_B = 0        1/π = 1 + q100 q001 / q101
  2a_AB|C : R_A ⊥ R_B | Z, R_C = 0        1/π = 1 + q100 q010 / q110
  2a_BC|A : R_B ⊥ R_C | Z, R_A = 0        1/π = 1 + q010 q001 / q011
  2b      : no three-way interaction       1/π = 1 + q100 q010 q001 q111 / (q110 q101 q011)
General form: 1/π = 1 + odds, odds = Π_{r∈S} q_r^{s_r}.

Estimators of TP_g = Σ_true 1{edge ∈ g} (and N with g = everything):
  union      : Σ_obs h
  ipw2_AB    : two-list IPW with A and B only (the old estimator)
  ipw3_<a>   : Σ_obs h / π(Z), shared q (one π for every builder; needs g ⊥ R | Z)
  ipw3h_<a>  : same with q fitted on (Z, h, h × MeSH group), builder-specific
  os3_<a>    : one-step / EIF weight w = 1 + odds · s_r 1{r ∈ S} / q_r, shared q (reduces to the paper's full
               weight when K = 2)
Ideal lists only (lists ∩ T). Cluster bootstrap over drugs, refitting q.

usage: python -I run_crc3.py --lists "BXold,LR,MR;BXh4,LR,MR" --builders Q14,Q14W,L8M,KR5,KR10,KR25 \
       --probes qwen7,llama8 --boot 200 --workers 8 --tag three
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PI_MIN, Q_MIN = 0.05, 1e-3
HIST = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
IDX = {h: i for i, h in enumerate(HIST)}
ASSUME = {
    "2a_AC|B": [((1, 0, 0), 1), ((0, 0, 1), 1), ((1, 0, 1), -1)],
    "2a_AB|C": [((1, 0, 0), 1), ((0, 1, 0), 1), ((1, 1, 0), -1)],
    "2a_BC|A": [((0, 1, 0), 1), ((0, 0, 1), 1), ((0, 1, 1), -1)],
    "2b": [(h, 1 if sum(h) % 2 == 1 else -1) for h in HIST],
}


def load_set3(name):
    """BXh<k>: PubTator 'treat' pairs with >= 1 paper in hash buckets 0..k-1 (k/8 of all papers, no date cut-off)."""
    if name.startswith("BXh"):
        k = int(name[3:])
        b = pd.read_parquet(ROOT / "work/pubtator_buckets.parquet")
        s = b[b[[f"t{i}" for i in range(k)]].sum(axis=1) > 0]
        return R.clean(zip(s.drug, s.dis))
    return R.load_set(name)


def trial_feats(pairs):
    """drug- and disease-level trial counts (allowed in Z: not pair-level, so they do not define list CT)"""
    dt = pd.read_csv(ROOT / "work/trials/drug_trials.csv").set_index("drug").n_trials
    st = pd.read_csv(ROOT / "work/trials/dis_trials.csv").set_index("dis").n_trials
    F = np.column_stack([np.log1p(dt.reindex([p[0] for p in pairs]).fillna(0).values),
                         np.log1p(st.reindex([p[1] for p in pairs]).fillna(0).values)])
    return (F - F.mean(0)) / (F.std(0) + 1e-9)


TWOWAY = False  # --twoway: also a drug x disease (pigeonhole) bootstrap
HELDOUT_LIT = False  # --heldout-lit: Z gets PubTator 'treat' counts from papers that list A never uses


def heldout_lit_feats(pairs):
    """pair-level literature mass from hash buckets 4..7, disjoint from the buckets that build BXh1 / BXh2 (0..1),
    so it measures how much literature an edge has without defining any list (positivity holds)"""
    b = pd.read_parquet(ROOT / "work/pubtator_buckets.parquet").set_index(["drug", "dis"])
    v = np.log1p(b[[f"t{i}" for i in range(4, 8)]].sum(axis=1).reindex(list(pairs)).fillna(0).values)
    return np.column_stack([(v - v.mean()) / (v.std() + 1e-9), (v > 0).astype(float)])


def build_X(pairs, names_lists):
    X, grp, names = R.featurize(pairs, False)  # every setting has a PubTator list, so no pair-level PubTator counts
    if any(n.startswith("CT") for n in names_lists):
        X = np.column_stack([X, trial_feats(pairs)]); names = names + ["drug_trials", "dis_trials"]
    if HELDOUT_LIT:
        assert all(n in ("BXh1", "BXh2") or not n.startswith("BX") for n in names_lists), "needs A from buckets 0..1"
        X = np.column_stack([X, heldout_lit_feats(pairs)]); names = names + ["lit_other", "lit_other_pos"]
    return X, grp, names


def fit7(X, y, clu, n_rep=5, seed=0, C=0.5):
    us = np.unique(clu)
    rng = np.random.default_rng(seed)
    S = np.zeros((len(y), 7))
    for _ in range(n_rep):
        half = set(rng.permutation(us)[: len(us) // 2])
        te_mask = np.array([c in half for c in clu])
        for te in (te_mask, ~te_mask):
            clf = LogisticRegression(C=C, max_iter=3000).fit(X[~te], y[~te])
            full = np.zeros((te.sum(), 7)); full[:, clf.classes_] = clf.predict_proba(X[te])
            S[te] += full
    S /= n_rep
    return np.maximum(S, Q_MIN)


CELL_MAIN = np.array(HIST, float)                                        # 7 x 3: R_A, R_B, R_C
CELL_PAIR = np.array([[h[0] * h[1], h[0] * h[2], h[1] * h[2]] for h in HIST], float)  # 7 x 3: AB, AC, BC


def _ll_fit(Xm, W, y, lam=1e-3):
    """Log-linear model of the capture history with no three-way term, fitted on observed edges only
    (truncated multinomial): eta_r = sum_j r_j Xm b_j + sum_{j<k} r_j r_k W g_jk, eta_000 = 0.
    Main effects use the full Z, pairwise interactions a compact W. Returns the parameter vector."""
    from scipy.optimize import minimize
    n, p = Xm.shape; pw = W.shape[1]
    Y = np.zeros((n, 7)); Y[np.arange(n), y] = 1

    def f(th):
        b = th[: 3 * p].reshape(p, 3); g = th[3 * p:].reshape(pw, 3)
        eta = (Xm @ b) @ CELL_MAIN.T + (W @ g) @ CELL_PAIR.T
        eta -= eta.max(1, keepdims=True)
        Q = np.exp(eta); Q /= Q.sum(1, keepdims=True)
        nll = -np.sum(Y * np.log(np.maximum(Q, 1e-300))) / n
        G = (Q - Y) / n
        gb = Xm.T @ (G @ CELL_MAIN); gg = W.T @ (G @ CELL_PAIR)
        pen_b = b.copy(); pen_b[0] = 0; pen_g = g.copy(); pen_g[0] = 0  # no penalty on intercepts
        nll += lam / 2 * (np.sum(pen_b ** 2) + np.sum(pen_g ** 2))
        return nll, np.concatenate([(gb + lam * pen_b).ravel(), (gg + lam * pen_g).ravel()])

    return minimize(f, np.zeros(3 * p + 3 * pw), jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x, p, pw


def _ll_odds(th, p, pw, Xm, W):
    b = th[: 3 * p].reshape(p, 3); g = th[3 * p:].reshape(pw, 3)
    eta = (Xm @ b) @ CELL_MAIN.T + (W @ g) @ CELL_PAIR.T
    return np.minimum(1 / np.exp(eta).sum(1), 1 / PI_MIN - 1)  # p000 / P(observed), with eta_000 = 0


def fit_ll2b(Xm, W, y, clu, n_rep=5, seed=0):
    Xm = np.column_stack([np.ones(len(y)), Xm]); W = np.column_stack([np.ones(len(y)), W])
    us = np.unique(clu); rng = np.random.default_rng(seed)
    od = np.zeros(len(y))
    for _ in range(n_rep):
        half = set(rng.permutation(us)[: len(us) // 2])
        te_mask = np.array([c in half for c in clu])
        for te in (te_mask, ~te_mask):
            th, p, pw = _ll_fit(Xm[~te], W[~te], y[~te])
            od[te] += _ll_odds(th, p, pw, Xm[te], W[te])
    return od / n_rep


def odds_of(S, a):
    lo = sum(s * np.log(S[:, IDX[h]]) for h, s in ASSUME[a])
    return np.minimum(np.exp(lo), 1 / PI_MIN - 1)


def os_weight(S, pat, a):
    od = odds_of(S, a)
    w = np.ones(len(pat))
    for h, s in ASSUME[a]:
        k = pat == IDX[h]
        w[k] = 1 + od[k] * s / S[k, IDX[h]]
    return w


def estimate(pat, X, clu, H, nMs, gcols, n_rep=5, seed=0, with_h=True, wcols=None):
    """H: n x n_builders hit matrix on the pool. Returns {builder_index: {estimator: (TP, N)}}."""
    S = fit7(X, pat, clu, n_rep, seed)
    hist = np.array(HIST)[pat]
    ab = (hist[:, 0] + hist[:, 1]) > 0
    pat2 = np.where(hist[:, 0] & ~hist[:, 1], 0, np.where(~hist[:, 0] & hist[:, 1], 1, 2))[ab]
    pi2, *_ = R.fit_pattern(X[ab], pat2, clu[ab], n_rep=n_rep, seed=seed)
    w2 = np.zeros(len(pat)); w2[ab] = 1 / pi2
    Wsh = {"union": np.ones(len(pat)), "ipw2_AB": w2}
    for a in ASSUME:
        Wsh[f"ipw3_{a}"] = 1 + odds_of(S, a)
        Wsh[f"os3_{a}"] = os_weight(S, pat, a)
    Wc = X[:, wcols]
    Wsh["ll2b"] = 1 + fit_ll2b(X, Wc, pat, clu, n_rep, seed)
    out = {}
    for j in range(H.shape[1]):
        h = H[:, j]
        W = dict(Wsh)
        if with_h:
            Xh = np.column_stack([X, h, h[:, None] * X[:, gcols]])
            Sh = fit7(Xh, pat, clu, n_rep, seed)
            for a in ASSUME:
                W[f"ipw3h_{a}"] = 1 + odds_of(Sh, a)
            W["ll2bh"] = 1 + fit_ll2b(Xh, np.column_stack([Wc, h]), pat, clu, n_rep, seed)
        out[j] = {k: (float(np.sum(w * h)), float(np.sum(w))) for k, w in W.items()}
        out[j]["_balance"] = (np.bincount(pat[h == 1], minlength=7).tolist(), S[h == 1].mean(axis=0).tolist())
    return out


_G = {}


def _init(state):
    _G.update(state)


def _boot(arg):
    bi, mode = arg
    g = _G
    if mode == "twoway":  # pigeonhole bootstrap (Owen 2007): resample drugs and diseases independently;
        rng = np.random.default_rng(5000 + bi)  # an edge (d, s) is repeated cd[d] * cs[s] times
        cd = np.bincount(rng.integers(0, g["n_drugs"], g["n_drugs"]), minlength=g["n_drugs"])
        cs = np.bincount(rng.integers(0, g["n_dis"], g["n_dis"]), minlength=g["n_dis"])
        w = cd[g["pool_d"]] * cs[g["pool_s"]]
        ii = np.repeat(np.arange(len(w)), w); cl = g["pool_d"][ii]
        nMb = [float(np.sum(cd[md] * cs[ms])) for md, ms in g["M_idx"]]
        e = estimate(g["pat"][ii], g["X"][ii], cl, g["H"][ii], nMb, g["gcols"], n_rep=1, seed=bi, wcols=g["wcols"])
        return {j: {k: v[0] / nMb[j] for k, v in d.items() if not k.startswith("_")} for j, d in e.items()}
    rng = np.random.default_rng(1000 + bi)
    ds = rng.choice(g["all_drugs"], size=len(g["all_drugs"]), replace=True)
    ii, cl = [], []
    for j, d in enumerate(ds):
        if d in g["idx_by_drug"]:
            ii.append(g["idx_by_drug"][d]); cl.append(np.full(len(g["idx_by_drug"][d]), j))
    ii = np.concatenate(ii); cl = np.concatenate(cl)
    nMb = [float(m.reindex(ds).fillna(0).sum()) for m in g["Mdrug"]]
    e = estimate(g["pat"][ii], g["X"][ii], cl, g["H"][ii], nMb, g["gcols"], n_rep=1, seed=bi, wcols=g["wcols"])
    return {j: {k: v[0] / nMb[j] for k, v in d.items() if not k.startswith("_")} for j, d in e.items()}


def truth_checks(A, B, C, X_T, Tl):
    """validation only: log OR of each assumed-independent pair given Z within the conditioning stratum"""
    Ry = {k: np.array([p in s for p in Tl]).astype(int) for k, s in (("A", A), ("B", B), ("C", C))}
    res = {"cells": {f"{a}{b}{c}": int(((Ry['A'] == a) & (Ry['B'] == b) & (Ry['C'] == c)).sum())
                     for a in (0, 1) for b in (0, 1) for c in (0, 1)}}
    for j, k, l in [("A", "C", "B"), ("A", "B", "C"), ("B", "C", "A")]:
        lo = []
        for v in (0, 1):
            m = Ry[l] == v
            clf = LogisticRegression(C=10.0, max_iter=5000).fit(np.column_stack([Ry[k][m], X_T[m]]), Ry[j][m])
            lo.append(float(clf.coef_[0][0]))
        res[f"logOR_{j}{k}|{l}=0"], res[f"logOR_{j}{k}|{l}=1"] = lo
    # 2b in one model: logit P(A | B, C, Z) with a B x C term; its coefficient is the three-way interaction
    D = np.column_stack([Ry["B"], Ry["C"], Ry["B"] * Ry["C"], X_T])
    res["threeway"] = float(LogisticRegression(C=10.0, max_iter=5000).fit(D, Ry["A"]).coef_[0][2])
    return res


def run_setting(a, b, c, builders, n_boot, workers):
    T = R.truth()["T"]
    A, B, C = load_set3(a) & T, load_set3(b) & T, load_set3(c) & T
    pool = sorted(A | B | C)
    pat = np.array([IDX[(int(p in A), int(p in B), int(p in C))] for p in pool])
    X, grp, names = build_X(pool, (a, b, c))
    gcols = [i for i, n in enumerate(names) if n.startswith("g_")]
    wcols = [i for i, n in enumerate(names) if n in ("probe_qwen7", "probe_llama8", "drug_pmids", "dis_pmids")]
    clu = np.array([p[0] for p in pool])
    Tl = sorted(T)
    X_T, _, _ = build_X(Tl, (a, b, c))
    diag = truth_checks(A, B, C, X_T, Tl)
    diag.update({"cov": [len(A) / len(T), len(B) / len(T), len(C) / len(T)], "pool": len(pool),
                 "missed_by_all": 1 - len(pool) / len(T)})
    Ms = [load_set3(bn) for bn in builders]
    H = np.column_stack([np.array([p in M for p in pool]).astype(float) for M in Ms])
    nMs = [len(M) for M in Ms]
    est = estimate(pat, X, clu, H, nMs, gcols, wcols=wcols)
    S = fit7(X, pat, clu)
    diag["positivity"] = {a_: float(np.mean(odds_of(S, a_) >= 1 / PI_MIN - 1 - 1e-9)) for a_ in ASSUME}
    all_drugs = np.array(sorted(R.truth()["drugs"]))
    all_dis = sorted(R.truth()["dis"])
    di = {d: i for i, d in enumerate(all_drugs)}; si = {u: i for i, u in enumerate(all_dis)}
    state = {"pat": pat, "X": X, "H": H, "gcols": gcols, "wcols": wcols, "all_drugs": all_drugs,
             "idx_by_drug": {d: np.where(clu == d)[0] for d in np.unique(clu)},
             "Mdrug": [pd.Series([p[0] for p in M]).value_counts() for M in Ms],
             "n_drugs": len(all_drugs), "n_dis": len(all_dis),
             "pool_d": np.array([di[p[0]] for p in pool]), "pool_s": np.array([si[p[1]] for p in pool]),
             "M_idx": [(np.array([di[p[0]] for p in M]), np.array([si[p[1]] for p in M])) for M in Ms]}
    boots, boots2 = [], []
    if n_boot:
        with Pool(workers, initializer=_init, initargs=(state,)) as pool_:
            boots = pool_.map(_boot, [(i, "drug") for i in range(n_boot)])
            if TWOWAY:
                boots2 = pool_.map(_boot, [(i, "twoway") for i in range(n_boot)])
    rows, bal = [], {}
    for j, bn in enumerate(builders):
        M = Ms[j]; tp = len(M & T); trp, trr = tp / len(M), tp / len(T)
        obs, ex = est[j]["_balance"]
        obs = np.array(obs, float); ex = np.array(ex) / np.sum(ex) * obs.sum()
        bal[bn] = {"obs": (obs / obs.sum()).tolist(), "exp": (ex / ex.sum()).tolist(),
                   "p": float(chisquare(obs, ex).pvalue)}
        for k, (TPh, Nh) in est[j].items():
            if k.startswith("_"):
                continue
            prec = TPh / nMs[j]
            bs = [bt[j][k] for bt in boots]
            lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
            bs2 = [bt[j][k] for bt in boots2]
            lo2, hi2 = (np.percentile(bs2, [2.5, 97.5]) if bs2 else (np.nan, np.nan))
            rows.append({"A": a, "B": b, "C": c, "builder": bn, "estimator": k, "prec": prec, "ci_lo": lo,
                         "ci_hi": hi, "truth": trp, "err": prec - trp, "rel_err": prec / trp - 1,
                         "covers": bool(lo <= trp <= hi) if bs else None, "ci2_lo": lo2, "ci2_hi": hi2,
                         "covers2": bool(lo2 <= trp <= hi2) if bs2 else None, "rec": TPh / Nh, "rec_truth": trr,
                         "N": Nh, "N_truth": len(T)})
    diag["balance"] = bal
    return rows, {f"{a}|{b}|{c}": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--builders", required=True)
    ap.add_argument("--probes", default="qwen7,llama8")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="three")
    ap.add_argument("--heldout-lit", action="store_true")
    ap.add_argument("--twoway", action="store_true")
    x = ap.parse_args()
    R.PROBES[:] = [p for p in x.probes.split(",") if p]
    global HELDOUT_LIT, TWOWAY
    HELDOUT_LIT = x.heldout_lit; TWOWAY = x.twoway
    builders = x.builders.split(",")
    rows, detail = [], {}
    for s in x.lists.split(";"):
        a, b, c = s.split(",")
        r, d = run_setting(a, b, c, builders, x.boot, x.workers)
        rows += r; detail.update(d)
        df = pd.DataFrame(r)
        key = f"{a}|{b}|{c}"
        dd = d[key]
        print(f"\n=== A={a} B={b} C={c} | coverage {np.round(dd['cov'], 2).tolist()} | missed by all {dd['missed_by_all']:.3f}")
        print("  truth checks (log OR):", {k: round(v, 2) for k, v in dd.items() if k.startswith("logOR")},
              "| three-way (one model):", round(dd["threeway"], 2))
        print("  cells:", dd["cells"], "| share of pool at the pi floor:", {k: round(v, 3) for k, v in dd["positivity"].items()})
        print("  balance p:", {k: f"{v['p']:.1e}" for k, v in dd["balance"].items()})
        tab = df.pivot_table(index="estimator", columns="builder", values="err", sort=False) * 100
        tab = tab[builders]
        llm = [b_ for b_ in builders if not b_.startswith("KR")]; kge = [b_ for b_ in builders if b_.startswith("KR")]
        tab["LLM_MAE"] = tab[llm].abs().mean(axis=1)
        rel = df.pivot_table(index="estimator", columns="builder", values="rel_err", sort=False)[kge] * 100
        tab["KGE_relerr"] = rel.mean(axis=1)
        if df.covers.notna().any():
            cov = df.assign(covers=df.covers.astype(float)).pivot_table(
                index="estimator", columns="builder", values="covers", sort=False, aggfunc="first")
            tab["cover_LLM"] = cov[llm].sum(axis=1); tab["cover_KGE"] = cov[kge].sum(axis=1)
        print(tab.round(1).to_string())
    pd.DataFrame(rows).to_csv(ROOT / f"results/{x.tag}_summary.csv", index=False)
    json.dump(detail, open(ROOT / f"results/{x.tag}_detail.json", "w"), indent=1)


if __name__ == "__main__":
    main()
