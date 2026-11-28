"""Sanity check with a known total: why estimate-vs-budget curves rise.
A population of N idea types with per-call probabilities p_i; each call draws one type.
Same design as the pilot: 4 streams, B/4 calls each, A = A1 u A2, B = B1 u B2.
Scenarios:  equal p_i;  skewed p_i (Zipf) with Z = noise;  skewed with Z = log p_i (+ noise).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
N, REPS = 300, 50


def chap(RA, RB):
    return (RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1


def ipw(RA, RB, Z):
    O = (RA + RB) > 0
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    if len(np.unique(y)) < 3:
        return np.nan
    u = LogisticRegression(C=1.0, max_iter=3000).fit(Z[O], y).predict_proba(Z[O])
    return ((u[:, 0] + u[:, 2]) * (u[:, 1] + u[:, 2]) / u[:, 2]).sum()


zipf = 1 / np.arange(1, N + 1) ** 1.1
zipf /= zipf.sum()
lp = np.log(zipf)
SCEN = {"equal p": (np.full(N, 1 / N), rng.normal(size=(N, 1))),
        "skewed p, Z = noise": (zipf, rng.normal(size=(N, 1))),
        "skewed p, Z = log p + noise": (zipf, ((lp - lp.mean()) / lp.std() + 0.3 * rng.normal(size=N))[:, None]),
        "skewed p, Z = log p (exact)": (zipf, ((lp - lp.mean()) / lp.std())[:, None])}
print(f"true N = {N}; Zipf top type share {zipf[0]:.2f}; mean over {REPS} runs")
print(f"{'scenario':30s} {'B':>5s} {'obs':>6s} {'chapman':>8s} {'ipw':>7s}")
for name, (p, Z) in SCEN.items():
    for B in (100, 200, 400, 800, 1600, 6400):
        o, c, w = [], [], []
        for _ in range(REPS):
            RA = np.zeros(N, int); RB = np.zeros(N, int)
            RA[rng.choice(N, B // 2, p=p)] = 1
            RB[rng.choice(N, B // 2, p=p)] = 1
            o.append(((RA + RB) > 0).sum()); c.append(chap(RA, RB)); w.append(ipw(RA, RB, Z))
        print(f"{name:30s} {B:5d} {np.mean(o):6.1f} {np.mean(c):8.1f} {np.nanmean(w):7.1f}")
