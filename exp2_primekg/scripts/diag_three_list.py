"""Validation-only checks (uses the truth T) for a third list C added to A = BXold, B = LR.

For each candidate C and each way of identifying the missing cell with three lists:
  J=2, pair (j,k) independent given Z among edges the third list l missed:  log OR(R_j, R_k | Z, R_l = 0) should be 0
  J=3, no three-way interaction:  log OR(R_j, R_k | Z, R_l = 1) - log OR(R_j, R_k | Z, R_l = 0) should be 0
Also reports how many true edges are missed by all three lists, overall and among each builder's true hits.
Usage: python scripts/diag_three_list.py MR QM
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402

T = R.truth()["T"]
Tl = sorted(T)
R.PROBES[:] = ["qwen7", "llama8"]
X, _, _ = R.featurize(Tl, False)
base = {"A": R.load_set("BXold") & T, "B": R.load_set("LR") & T}
builders = {b: R.load_set(b) for b in ["Q14", "L8M", "KR5", "KR25"]}


def log_or(y, x, mask):
    """log odds ratio of y on x given Z, among rows in mask (logistic regression, weak penalty)."""
    clf = LogisticRegression(C=10.0, max_iter=5000).fit(np.column_stack([x[mask], X[mask]]), y[mask])
    return float(clf.coef_[0][0])


for cname in sys.argv[1:] or ["MR", "QM"]:
    lists = {**base, "C": R.load_set(cname) & T}
    Ry = {k: np.array([p in s for p in Tl]).astype(int) for k, s in lists.items()}
    n000 = (Ry["A"] + Ry["B"] + Ry["C"] == 0)
    print(f"\n=== C = {cname}: coverage A {Ry['A'].mean():.2f} B {Ry['B'].mean():.2f} C {Ry['C'].mean():.2f}; "
          f"missed by all three {n000.mean():.3f} (A,B only: {((Ry['A'] + Ry['B']) == 0).mean():.3f})")
    cells = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                cells[f"{a}{b}{c}"] = int(((Ry["A"] == a) & (Ry["B"] == b) & (Ry["C"] == c)).sum())
    print("  cells (ABC):", cells)
    print("  log OR given Z (0 = assumption holds; OR in brackets)")
    for j, k, l in [("A", "B", "C"), ("A", "C", "B"), ("B", "C", "A")]:
        m0, m1 = Ry[l] == 0, Ry[l] == 1
        lo0, lo1 = log_or(Ry[j], Ry[k], m0), log_or(Ry[j], Ry[k], m1)
        print(f"    {j}-{k} among {l}=0: {lo0:+.2f} (OR {np.exp(lo0):.2f}) | among {l}=1: {lo1:+.2f} (OR {np.exp(lo1):.2f}) "
              f"| three-way {lo1 - lo0:+.2f}")
    print("  share of builders' true hits missed by all three lists (vs by A and B only)")
    for b, M in builders.items():
        h = np.array([p in M for p in Tl])
        print(f"    {b:5s} {n000[h].mean():.3f}  ({((Ry['A'] + Ry['B'])[h] == 0).mean():.3f})")
