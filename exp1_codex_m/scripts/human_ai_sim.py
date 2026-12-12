"""Simulation of the human + AI estimator when the assumptions hold and when each one fails.

usage: python -I human_ai_sim.py OUT_JSON [REPS]

X = latent evidence of an individual (how visible / how clearly true).  Y ~ Bern(sigmoid(X)).
S0  holds      : AI finds by a process that depends on Y only; AI score f = X; human finds by X.
S1  A1 fails   : AI finds by thresholding the same evidence (A depends on X), human also finds by X.
S1w S1 fixed   : X = W + V with W observed for everyone; A and H depend on W only; estimator stratified on W.
S2  A2 fails   : AI score is a noisy copy f = X + noise; human finds by the true X (sees more than f).
S3  positives  : human list contains only Y = 1 individuals (the usual annotation list).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human_ai import estimate, lincoln_petersen  # noqa: E402

OUT = sys.argv[1]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
NPOP = 20000


def bins(f, A, k=10):
    q = np.quantile(f[A == 1], np.linspace(0, 1, k + 1)[1:-1])
    return np.where(A == 1, np.searchsorted(q, f), -1)


def draw(sc, rng):
    if sc == "S1w":
        W = rng.choice([-1.0, 0.0, 1.0], NPOP)
        X = 1.2 * W + rng.normal(0, 1, NPOP)
    else:
        W = None
        X = rng.normal(0, 1.5, NPOP)
    Y = rng.binomial(1, sig(X))
    if sc in ("S0", "S2", "S3"):
        A = rng.binomial(1, np.where(Y == 1, 0.6, 0.3))
    elif sc == "S1":
        A = rng.binomial(1, sig(-0.3 + 1.5 * X))
    else:
        A = rng.binomial(1, sig(-0.3 + 1.5 * W))
    f = X + (rng.normal(0, 1.5, NPOP) if sc == "S2" else 0)
    if sc == "S3":
        H = rng.binomial(1, 0.5 * Y)
    elif sc == "S1w":
        H = rng.binomial(1, sig(-0.5 + 1.0 * W))
    else:
        H = rng.binomial(1, sig(-0.5 + 1.0 * X))
    return A, H, Y, f, W


res = {}
for sc in ["S0", "S1", "S1w", "S2", "S3"]:
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(REPS):
        A, H, Y, f, W = draw(sc, rng)
        fb = bins(f, A)
        e = estimate(A, H, Y, fb)
        row = dict(N1=e["N"][1], mu=e["mu"], N1_true=Y.sum(), mu_true=Y.mean(),
                   prec_true=Y[A == 1].mean(), LP_total=lincoln_petersen(A, H), N_true=NPOP)
        # AI precision on its own list (needs Assumption 2 only)
        num = sum(((A == 1) & (fb == b)).sum() * Y[(A == 1) & (H == 1) & (fb == b)].mean()
                  for b in np.unique(fb[A == 1]) if ((A == 1) & (H == 1) & (fb == b)).any())
        row["prec"] = num / A.sum()
        if W is not None:
            ew = estimate(A, H, Y, fb, W=W)
            row.update(N1_w=ew["N"][1], mu_w=ew["mu"])
        # oracle: Y known on the AI list too, so only Assumption 1 matters
        eo = estimate(A, H, Y, np.where(A == 1, Y, -1))
        row.update(N1_oracle=eo["N"][1])
        rows.append(row)
    r = {k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]}
    r["mu_sd"] = float(np.nanstd([x["mu"] for x in rows]))
    r["N1_relbias_pct"] = 100 * (r["N1"] / r["N1_true"] - 1)
    r["N1_oracle_relbias_pct"] = 100 * (r["N1_oracle"] / r["N1_true"] - 1)
    if "N1_w" in r:
        r["N1_w_relbias_pct"] = 100 * (r["N1_w"] / r["N1_true"] - 1)
    res[sc] = r
    print(sc, {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
