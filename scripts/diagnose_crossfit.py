"""Cross-fitting and Z-leakage check on the same sub-run world as diagnose_mech.py (independent calls with
replacement from each list's own pool; truth = types either pool can produce).

Two questions, kept apart:
  fit     in-sample (current: the softmax is fitted and evaluated on the same observed types) vs
          cross-fitted (K-fold over observed types, stratified by pattern; each type's pi-hat comes from a
          model that did not see that type)
  Z       lme (current: log-mean-exp over ALL of the type's items in the sub-run, so a type caught in both
          lists has more items and, by Jensen, a higher value: Z depends on the capture pattern) vs
          one item (the same feature from ONE randomly chosen observed item of the type: its distribution
          does not depend on how many times the type was caught, in the same-pool designs)
Blocks: lp_lme (core sentence), lp_canon (canonical sentence), mode_sim, all three. Plus an oracle ceiling
(Z = log of the type's pool frequency; uses pool counts, a ceiling only, never an estimator).
Writes data/qwen_mech/diagnose_crossfit_{q}.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load, type_feats, labels, fit_ipw, make, ipw_from_proba, draw_items
from diagnose_mech import DESIGNS, pool

ITEM_COL = {"lp_lme": ("lp_title", [1]), "lp_canon": ("lp_canon", [1]), "mode_sim": ("mode_sim_raw", [0, 1])}


def crossfit_ipw(X, y, k=5, seed=0):
    cnt = np.bincount(y, minlength=3)
    k = int(min(k, cnt.min()))
    if k < 2:
        return None
    u = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
        u[te] = make("linear", 1.0).fit(X[tr], y[tr]).predict_proba(X[te])
    return ipw_from_proba(u)


def one_item(rng, d, sel, T):
    """For each type, one randomly chosen item among its observed items (-1 if unobserved)."""
    idx = rng.permutation(np.where(sel)[0])
    t, first = np.unique(d["ty"][idx], return_index=True)
    out = np.full(T, -1)
    out[t] = idx[first]
    return out


def task(D, q, tag, design, B, reps, seed):
    d = load(D, q, tag)
    a, b = DESIGNS[design]
    PA, PB = pool(d, a), pool(d, b)
    T, ty = d["T"], d["ty"]
    nA = nB = B // 2
    pA = np.bincount(ty[d["item_of_call"][PA][d["item_of_call"][PA] >= 0]], minlength=T) / len(PA)
    pB = np.bincount(ty[d["item_of_call"][PB][d["item_of_call"][PB] >= 0]], minlength=T) / len(PB)
    Nref = int(((pA + pB) > 0).sum())
    pi_true = 1 - (1 - pA) ** nA * (1 - pB) ** nB
    oracle = np.log(np.maximum((pA + pB) / 2, 1e-12))[:, None]
    blocks = [k for k in ITEM_COL if ITEM_COL[k][0] in d["item"]]
    rng = np.random.default_rng(seed)
    acc = {}
    for rep in range(reps):
        ia, ib = draw_items(rng, d, PA, nA), draw_items(rng, d, PB, nB)
        sel = np.zeros(len(ty), bool); sel[ia] = True; sel[ib] = True
        RA = np.zeros(T, int); RB = np.zeros(T, int)
        RA[ty[ia]] = 1; RB[ty[ib]] = 1
        O = (RA + RB) > 0
        y = labels(RA, RB, O)
        if len(np.unique(y)) < 3:
            continue
        Bk = type_feats(d, sel, O)
        it1 = one_item(rng, d, sel, T)
        Z = {"lme": {k: Bk[k][O] for k in blocks},
             "one": {k: d["item"][ITEM_COL[k][0]][it1[O]][:, ITEM_COL[k][1]] for k in blocks}}
        for zk in Z:
            Z[zk]["all3"] = np.concatenate([Z[zk][k] for k in blocks], 1)
        e = {"chapman": float((RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1),
             "true_pi": float((1 / pi_true[O]).sum()), "n11": int((y == 2).sum())}
        for zk, Zb in Z.items():
            for k, X in Zb.items():
                e[f"{k}|{zk}|in"] = fit_ipw(X, y)
                e[f"{k}|{zk}|cf"] = crossfit_ipw(X, y, seed=rep)
        e["oracle|in"] = fit_ipw(oracle[O], y)
        e["oracle|cf"] = crossfit_ipw(oracle[O], y, seed=rep)
        # leakage check: mean of the lme Z minus the one-item Z, among "11" types vs singly caught types
        for k in blocks:
            diff = (Z["lme"][k] - Z["one"][k])[:, 0]
            e[f"leak_{k}_11"] = float(diff[y == 2].mean()) if (y == 2).any() else None
            e[f"leak_{k}_single"] = float(diff[y != 2].mean())
        for k, v in e.items():
            if v is not None:
                acc.setdefault(k, []).append(v)
    r = {"q": q, "mapping": tag, "design": design, "B": B, "N_ref": Nref}
    for k, v in acc.items():
        v = np.array(v, float)
        r[k + "_med"] = float(np.median(v)); r[k + "_mean"] = float(v.mean()); r[k + "_n"] = len(v)
        r[k + "_q10"], r[k + "_q90"] = map(float, np.quantile(v, [.1, .9]))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_mech")
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--designs", default="iid,dom_dom,per_per")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    D = str(Path(a.data))
    tasks = [(q, t, g, int(B)) for q in a.qs.split(",") for t in a.tags.split(",")
             for g in a.designs.split(",") for B in a.budgets.split(",")]
    res = Parallel(n_jobs=a.jobs, verbose=2, backend="multiprocessing")(
        delayed(task)(D, q, t, g, B, a.reps if B < 3200 else max(a.reps // 2, 10), 4000 + k)
        for k, (q, t, g, B) in enumerate(tasks))
    for q in a.qs.split(","):
        json.dump([r for r in res if r["q"] == q], open(Path(D) / f"diagnose_crossfit_{q}.json", "w"), indent=1)
    for r in res:
        N = r["N_ref"]
        print(f"{r['q']}{r['mapping']} {r['design']:8s} B={r['B']:5d} N={N:4d} n11={r['n11_med']:.0f} "
              f"chap={r['chapman_med'] / N:.2f} true={r['true_pi_med'] / N:.2f} | " + " ".join(
                  f"{k}={r[k + '_med'] / N:.2f}({r[k + '_q90'] / N:.1f})"
                  for k in ["lp_canon|lme|in", "lp_canon|lme|cf", "lp_canon|one|in", "lp_canon|one|cf",
                            "all3|lme|in", "all3|lme|cf", "all3|one|in", "all3|one|cf", "oracle|in", "oracle|cf"]
                  if k + "_med" in r), flush=True)
    print("done")
