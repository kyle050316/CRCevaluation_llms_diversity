"""Cluster (head-entity) bootstrap of the CRC nuisance: every replicate refits the pattern model and stores
per-item weights, so that any model g can be evaluated afterwards without refitting.

mode full : rep 0 is the original data; reps 1..B resample head entities with replacement.
mode half : K random halves of the head entities (the "datasets" of a coverage check); inside each half,
            rep 0 is the half itself and reps 1..B resample its heads with replacement.

Stored per fit: head multiplicities (mult_head; item i has mult_head[head_codes[i]]) and, on observed items, multiplicity m (how often each item appears in the replicate) and
weights for CRC IPW / full weight -> IPW per Z / full weight with the enriched Z, and IPW / per-Z fallback with
the old Z.  Chapman-type and union estimators need no fit and are recomputed from m in the analysis.

usage: python -I boot_fit.py PKL POP SCORES OUT_NPZ MODE B [K] [C] [JOBS]
"""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1")
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402
import zfeat  # noqa: E402

PKL, POP, SCORES, OUT, MODE, B = sys.argv[1:7]
B = int(B)
K = int(sys.argv[7]) if len(sys.argv) > 7 else 0
C = sys.argv[8] if len(sys.argv) > 8 else "cv"
C = C if C == "cv" else float(C)
JOBS = int(sys.argv[9]) if len(sys.argv) > 9 else 8
A_, B_ = "llmall", "struct"

items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
R1, R2 = items[f"R_{A_}"].values.astype(float), items[f"R_{B_}"].values.astype(float)
obs = (R1 + R2) > 0
oi = np.flatnonzero(obs)                       # observed items; everything below lives on these rows
pattern = np.where((R1 * R2) == 1, 2, np.where(R1 == 1, 0, 1))[oi]
r1, r2 = R1[oi], R2[oi]
X_old, X_new, _ = zfeat.build(items, A_, B_, POP, SCORES)
X_old, X_new = X_old[oi], X_new[oi]
heads_all = items.h.values
heads = heads_all[oi]
uh, hcode_all = np.unique(heads_all, return_inverse=True)   # resampling units: every head in the pool
hcode = hcode_all[oi]
EST = ["ipw_new", "fb_new", "dr_new", "ipw_old", "fb_old"]


def fit(mult_head, seed):
    """mult_head: multiplicity of each head.  Returns item multiplicity on observed rows and weights."""
    warnings.filterwarnings("ignore")
    m = mult_head[hcode]
    idx = np.repeat(np.arange(len(oi)), m)
    out = {"m": m.astype(np.int16)}
    for tag, X in [("new", X_new), ("old", X_old)]:
        s_rep = crc.crossfit_q(X[idx], pattern[idx], heads[idx], np.ones(len(idx), bool), np.ones(len(idx), bool),
                               5, C=C, seed=seed)
        s = np.full((len(oi), 3), np.nan)
        s[idx] = s_rep                                         # copies of an item share a fold, so identical
        w = np.full(len(oi), np.nan)
        ok = m > 0
        wt = crc.weights(r1[ok], r2[ok], s[ok])
        for key in (["ipw", "dr_fb_z", "dr"] if tag == "new" else ["ipw", "dr_fb_z"]):
            ww = w.copy()
            ww[ok] = wt[key]
            name = {"ipw": "ipw", "dr_fb_z": "fb", "dr": "dr"}[key] + "_" + tag
            out[name] = ww.astype(np.float32)
    return out


def boot_mults(base, n, rng):
    """base: 0/1 vector over heads (which heads form the dataset). Rep 0 = base, reps 1..n resample them."""
    hs = np.flatnonzero(base)
    res = [base.astype(np.int64)]
    for _ in range(n):
        draw = rng.choice(hs, size=len(hs), replace=True)
        res.append(np.bincount(draw, minlength=len(uh)))
    return res


rng = np.random.default_rng(12345)
if MODE == "full":
    plans = [(0, b, mh) for b, mh in enumerate(boot_mults(np.ones(len(uh), np.int64), B, rng))]
else:
    plans = []
    for k in range(K):
        half = np.zeros(len(uh), np.int64)
        half[rng.choice(len(uh), size=len(uh) // 2, replace=False)] = 1
        plans += [(k, b, mh) for b, mh in enumerate(boot_mults(half, B, rng))]
print(MODE, "fits:", len(plans), "observed rows:", len(oi), "C:", C, flush=True)
t0 = time.time()
res = Parallel(n_jobs=JOBS, verbose=5)(delayed(fit)(mh, 1000 * k + b) for k, b, mh in plans)
print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
np.savez_compressed(OUT, obs_index=oi, half=np.array([p[0] for p in plans]), rep=np.array([p[1] for p in plans]),
                    m=np.stack([r["m"] for r in res]), head_codes=hcode_all.astype(np.int32),
                    mult_head=np.stack([p[2] for p in plans]).astype(np.int8),
                    **{e: np.stack([r[e] for r in res]).astype(np.float16 if MODE == "half" else np.float32)
                       for e in EST})
