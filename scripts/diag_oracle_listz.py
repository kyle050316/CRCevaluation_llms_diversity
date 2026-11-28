"""Oracle check for list designs: does a Z that knows each list's own frequency rescue them?
World as diagnose_mech (independent calls with replacement from each list's pool; truth = union).
Z variants (pool counts, so this is a ceiling, never a usable estimator):
  shared : log of the pooled frequency (one number per type, the same for both lists)
  listz  : (log pA, log pB) with pX = (K_X + 0.5) / M_X (the 0.5 keeps types one pool never produced finite)
Fits the same 3-class softmax as diagnose_big at C = 1 and C = 100. Also reports the share of the truth
that one of the pools never produced (no chance of being caught by both lists).
Writes data/qwen_mech/diag_oracle_listz_{q}.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load, labels, fit_ipw
from diagnose_mech import DESIGNS, pool, counts


def one(D, q, tag, g, B, reps, seed):
    d = load(D, q, tag); a, b = DESIGNS[g]
    PA, PB = pool(d, a), pool(d, b)
    KA, KB = counts(d, PA), counts(d, PB)
    pA, pB = KA / len(PA), KB / len(PB)
    U = (KA + KB) > 0; N = int(U.sum())
    zA, zB = np.log((KA + .5) / len(PA)), np.log((KB + .5) / len(PB))
    zS = np.log((KA + KB + .5) / (len(PA) + len(PB)))
    n = B // 2; pi = 1 - (1 - pA) ** n * (1 - pB) ** n
    rng = np.random.default_rng(seed)
    est = {k: [] for k in ("chapman", "shared_C1", "shared_C100", "listz_C1", "listz_C100", "true_pi")}
    for _ in range(reps):
        RA = np.zeros(d["T"], int); RB = np.zeros(d["T"], int)
        for P, R in ((PA, RA), (PB, RB)):
            it = d["item_of_call"][P[rng.integers(len(P), size=n)]]
            R[d["ty"][it[it >= 0]]] = 1
        O = (RA + RB) > 0; y = labels(RA, RB, O)
        est["chapman"].append(((RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1) / N)
        est["true_pi"].append((1 / pi[O]).sum() / N)
        for C in (1, 100):
            v = fit_ipw(zS[O][:, None], y, C=C); est[f"shared_C{C}"].append(np.nan if v is None else v / N)
            v = fit_ipw(np.c_[zA[O], zB[O]], y, C=C); est[f"listz_C{C}"].append(np.nan if v is None else v / N)
    r = {"q": q, "mapping": tag, "design": g, "B": B, "N": N,
         "share_one_pool_only": float(((KA == 0) | (KB == 0))[U].mean())}
    for k, v in est.items():
        v = np.array(v, float); v = v[np.isfinite(v)]
        r[k] = {"med": float(np.median(v)), "mean": float(np.mean(v)), "q10": float(np.quantile(v, .1)),
                "q90": float(np.quantile(v, .9))} if len(v) else None
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_mech"); ap.add_argument("--q", default="q1")
    ap.add_argument("--designs", default="iid,dom,mod,dom_dom"); ap.add_argument("--budgets", default="200,800,3200")
    ap.add_argument("--reps", type=int, default=30); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    tasks = [(t, g, B) for t in ("_thr12", "_thr08") for g in a.designs.split(",") for B in map(int, a.budgets.split(","))]
    res = Parallel(n_jobs=a.jobs, backend="multiprocessing")(
        delayed(one)(a.data, a.q, t, g, B, a.reps, 3000 + k) for k, (t, g, B) in enumerate(tasks))
    json.dump(res, open(Path(a.data) / f"diag_oracle_listz_{a.q}.json", "w"), indent=1)
    for r in res:
        print(f"{r['mapping']} {r['design']:8s} B={r['B']:5d} N={r['N']:5d} one-pool-only={r['share_one_pool_only']:.2f} " +
              " ".join(f"{k}={r[k]['med']:.2f}[{r[k]['q10']:.2f},{r[k]['q90']:.2f}]" for k in
                       ("chapman", "shared_C1", "shared_C100", "listz_C1", "listz_C100", "true_pi") if r[k]))
