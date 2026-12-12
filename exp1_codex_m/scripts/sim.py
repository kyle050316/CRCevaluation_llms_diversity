"""Controlled simulation: lists generated on the real CoDEx-M truth set, g fixed.

usage: python -I sim.py WORK_DIR OUT_CSV N_REPS N_JOBS
"""
import sys
import warnings
warnings.filterwarnings("ignore")
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

WORK, OUT, REPS, JOBS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
items = pd.read_pickle(f"{WORK}/items.pkl").reset_index(drop=True)
X = crc.design(items)
pos = items.label.values == 1
TRUE_PREC = 100 * (items.g & items.label).sum() / items.g.sum()
TRUE_REC = 100 * (items.g & items.label).sum() / pos.sum()
K = pos.sum()


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


rng0 = np.random.default_rng(123)
rels = items.r.unique()
re1 = dict(zip(rels, rng0.normal(0, 0.7, len(rels))))
re2 = dict(zip(rels, rng0.normal(0, 0.7, len(rels))))
f1 = 0.8 * z(items.deg_h) + 1.0 * items.cov_t_in_h.values + items.r.map(re1).values
f2 = 0.8 * z(items.deg_t) + 0.6 * z(items.len_ext_h) + items.r.map(re2).values
zg = z(items.g_score)


def calib(lin, target):
    """intercept so that the mean capture prob over true facts equals target"""
    lo, hi = -10, 10
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + lin[pos])))).mean() < target:
            lo = mid
        else:
            hi = mid
    return mid


def probs(mech, u):
    if mech == "S1_uniform":
        return np.full(len(items), 0.65), np.full(len(items), 0.55)
    if mech == "S2_covariate":
        l1, l2, t1, t2 = f1, f2, 0.65, 0.55
    elif mech == "S3_list_corr":
        l1, l2, t1, t2 = f1 + 1.0 * u, f2 + 1.0 * u, 0.65, 0.55
    elif mech == "S4_g_corr":
        l1, l2, t1, t2 = f1 + 1.0 * zg, f2, 0.65, 0.55
    elif mech == "S5_low_capture":
        l1, l2, t1, t2 = f1, f2, 0.35, 0.35
    elif mech == "S6_misspec":
        l1, l2, t1, t2 = f1 + 1.2 * (z(items.deg_h) ** 2 - 1) * items.cov_t_in_h.values, f2, 0.65, 0.55
    p1 = 1 / (1 + np.exp(-(calib(l1, t1) + l1)))
    p2 = 1 / (1 + np.exp(-(calib(l2, t2) + l2)))
    return p1, p2


MECHS = ["S1_uniform", "S2_covariate", "S3_list_corr", "S4_g_corr", "S5_low_capture", "S6_misspec"]


def one(mech, rep):
    rng = np.random.default_rng(10_000 * MECHS.index(mech) + rep)
    u = rng.normal(size=len(items))
    p1, p2 = probs(mech, u)
    R1 = (rng.random(len(items)) < p1).astype(float) * pos
    R2 = (rng.random(len(items)) < p2).astype(float) * pos
    pi_true = 1 - (1 - p1) * (1 - p2)
    obs = (R1 + R2) > 0
    g = items.g.values
    extra = {"mech": mech, "rep": rep,
             "prec_ipw_true": 100 * (g * obs / pi_true).sum() / g.sum(),
             "mean_p1": p1[pos].mean(), "mean_p2": p2[pos].mean()}
    return crc.evaluate(items, X, R1, R2, n_folds=5, seed=rep, extra=extra, C="cv")


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(m, r) for m in MECHS for r in range(REPS)]
    res = Parallel(n_jobs=JOBS, verbose=0)(delayed(one)(m, r) for m, r in jobs)
    df = pd.DataFrame(res)
    df["true_prec"], df["true_rec"], df["K"] = TRUE_PREC, TRUE_REC, K
    df.to_csv(OUT, index=False)
    print(f"done {len(df)} runs in {time.time() - t0:.0f}s; true precision {TRUE_PREC:.3f}")
