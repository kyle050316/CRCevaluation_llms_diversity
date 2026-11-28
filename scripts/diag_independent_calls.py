"""Fair simulation world: each call is an independent draw from the pool's empirical distribution
(calls drawn WITH replacement), so lists are exactly independent given the type and the truth is N_ref.
(Without replacement, a type seen once in the pool can never be in both lists: built-in negative
list dependence that biases CRC upward.)
Fits (all: conditional likelihood of 10 / 01 / 11 given observed, separate list intercepts, shared
slope, penalty 0.5 ||w||^2 on standardized Z, then N = sum 1 / P(observed | z)):
  logit, cloglog (link implied by independent calls), and sklearn 3-class softmax C = 1 (= fixed_*).
Z: log K + noise at R^2 in {1, .95, .8, .6, .4} (diagnostic only), real blocks, none (Chapman).
"""
import sys, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize

ROOT = Path.home() / "Downloads" / "idea_overlap_pilot"
sys.path.insert(0, str(ROOT / "scripts"))
D = str(ROOT / "data" / "qwen_big")
SETS = [("q1", "_thr12"), ("q1", "_thr08"), ("q2", "_thr12"), ("q2", "_thr08")]
BUD = [200, 800, 3200]
ZS = ["r2_1", "r2_0.95", "r2_0.8", "r2_0.6", "r2_0.4", "lp_lme", "mode_sim", "lp_full", "lpall", "z4"]
REPS = 30


def fit(X, y, link):
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    k = X.shape[1]
    lg = lambda e: -np.logaddexp(0, -e)

    def parts(th):
        eA = np.clip(th[0] + X @ th[2:], -30, 6); eB = np.clip(th[1] + X @ th[2:], -30, 6)
        if link == "cloglog":
            lA = np.log(-np.expm1(-np.exp(eA))); lB = np.log(-np.expm1(-np.exp(eB)))
            mA, mB = -np.exp(eA), -np.exp(eB)
        else:
            lA, lB, mA, mB = lg(eA), lg(eB), lg(-eA), lg(-eB)
        return lA, lB, mA, mB, np.log(-np.expm1(np.minimum(mA + mB, -1e-12)))

    def nll(th):
        lA, lB, mA, mB, lobs = parts(th)
        ll = np.where(y == 2, lA + lB, np.where(y == 0, lA + mB, mA + lB)) - lobs
        return -ll.sum() + 0.5 * (th[2:] ** 2).sum()

    r = minimize(nll, np.zeros(k + 2), method="L-BFGS-B")
    return float(np.exp(-parts(r.x)[4]).sum())


def task(q, tag, B, zname, seed):
    from diagnose_big import load, labels, type_feats, fit_ipw
    d = load(D, q, tag)
    T, M, ty, call_of = d["T"], d["M"], d["ty"], d["call_of"]
    K = np.bincount(ty, minlength=T); ref = K > 0; N = ref.sum()
    item_of_call = np.full(M, -1); item_of_call[call_of] = np.arange(len(call_of))
    rng = np.random.default_rng(seed)
    lk = np.log(np.maximum(K, 1)).astype(float)
    if zname.startswith("r2_"):
        r2 = float(zname[3:])
        Zfix = (lk + (rng.normal(0, np.sqrt(lk[ref].var() * (1 - r2) / r2), T) if r2 < 1 else 0))[:, None]
    p_obs = 1 - (1 - K / M) ** B
    out = {"logit": [], "cloglog": [], "softmax_C1": [], "chapman": [], "true_pi": []}
    for _ in range(REPS):
        ca, cb = rng.integers(M, size=B // 2), rng.integers(M, size=B // 2)
        ia, ib = item_of_call[ca], item_of_call[cb]
        ia, ib = ia[ia >= 0], ib[ib >= 0]
        RA = np.zeros(T, int); RB = np.zeros(T, int); RA[ty[ia]] = 1; RB[ty[ib]] = 1
        O = (RA + RB) > 0; y = labels(RA, RB, O)
        if len(np.unique(y)) < 3:
            continue
        sel = np.zeros(len(ty), bool); sel[ia] = True; sel[ib] = True
        if zname.startswith("r2_"):
            X = Zfix[O]
        else:
            Bk = type_feats(d, sel, O)
            X = (np.concatenate([Bk["lp_full"], Bk["lp_title"], Bk["lp_lme"], Bk["mode_sim"]], 1)
                 if zname == "lpall" else Bk[zname])[O]
        for link in ("logit", "cloglog"):
            out[link].append(fit(X, y, link) / N)
        v = fit_ipw(X, y)
        out["softmax_C1"].append(v / N if v is not None else np.nan)
        n1, n2, m = RA.sum(), RB.sum(), (RA * RB).sum()
        out["chapman"].append(((n1 + 1) * (n2 + 1) / (m + 1) - 1) / N)
        out["true_pi"].append((1 / p_obs[O]).sum() / N)
    return q, tag, B, zname, {k: (float(np.nanmean(v)), float(np.nanmedian(v))) for k, v in out.items()}


if __name__ == "__main__":
    tasks = [(q, t, B, z, 77 + k) for k, (q, t, B, z) in
             enumerate((q, t, B, z) for q, t in SETS for B in BUD for z in ZS)]
    res = Parallel(n_jobs=8, backend="multiprocessing")(delayed(task)(*a) for a in tasks)
    json.dump(res, open(Path(__file__).with_name("wr_test.json"), "w"))
    for q, t in SETS:
        print(f"\n{q}{t}: estimate / N_ref, median [mean]  (independent calls)")
        r0 = [r for r in res if r[0] == q and r[1] == t and r[3] == "r2_1"]
        print("  chapman   " + "  ".join(f"B={r[2]}: {r[4]['chapman'][1]:.2f}" for r in r0)
              + "   true_pi " + "  ".join(f"{r[4]['true_pi'][1]:.2f}" for r in r0))
        for z in ZS:
            row = [r for r in res if r[0] == q and r[1] == t and r[3] == z]
            print(f"  {z:9s} " + " | ".join(
                f"B={r[2]}: soft {r[4]['softmax_C1'][1]:.2f} logit {r[4]['logit'][1]:.2f} "
                f"cll {r[4]['cloglog'][1]:.2f} [{r[4]['cloglog'][0]:.2f}]" for r in row))
