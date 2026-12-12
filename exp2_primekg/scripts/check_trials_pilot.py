"""Validation-only check of list C = trial registry on the drugs fetched so far (uses T).

Pass criteria, fixed before the pilot (PROTOCOL_3list.md §4):
  2a (j-k | l=0) : OR(R_j, R_k | Z, R_l = 0) within [0.67, 1.5], and its 90% drug-bootstrap interval excludes neither
                   bound by much (reported, judged by eye)
  2b             : three-way interaction |log OR(j,k | l=1) - log OR(j,k | l=0)| <= 0.3
  positivity     : for the chosen 2a, the two cells next to the missing one each hold >= 5% of the observed edges
                   with R_l = 0; A must have no structural zero (BXold has one: drugs first studied after 2004)
Z is compact here (probes, drug/disease literature and trial counts): a pilot of a few hundred edges cannot carry
the ~60 features of the full Z.
usage: python -I check_trials_pilot.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R.PROBES[:] = ["qwen7", "llama8"]
drugs = {json.loads(l)["drug"] for l in open(ROOT / "work/trials/studies.jsonl")}
T = {p for p in R.truth()["T"] if p[0] in drugs}
Tl = sorted(T)
dr = np.array([p[0] for p in Tl]); ud = np.unique(dr)
print(f"pilot: {len(drugs)} drugs, {len(T)} true edges")


def lor(y, x, X, m):
    if m.sum() < 20 or len(np.unique(y[m])) < 2 or len(np.unique(x[m])) < 2:
        return np.nan
    return LogisticRegression(C=1.0, max_iter=5000).fit(np.column_stack([x[m], X[m]]), y[m]).coef_[0][0]


for c in ["CT", "CT2"]:
    C = R3.load_set3(c) & T
    for a in ["BXh2", "BXold"]:
        A, B = R3.load_set3(a) & T, R3.load_set3("LR") & T
        X, _, names = R3.build_X(Tl, (a, "LR", c))
        keep = [i for i, n in enumerate(names) if n.startswith("probe_") or n in ("drug_pmids", "dis_pmids", "drug_trials", "dis_trials")]
        X = X[:, keep]
        Ry = {k: np.array([p in s for p in Tl]).astype(int) for k, s in (("A", A), ("B", B), ("C", C))}
        print(f"\nA={a} B=LR C={c}: coverage A {Ry['A'].mean():.2f} B {Ry['B'].mean():.2f} C {Ry['C'].mean():.2f}; "
              f"C's true edges also in B {np.mean(Ry['B'][Ry['C'] == 1]):.2f}")
        rng = np.random.default_rng(0)
        for j, k, l in [("A", "C", "B"), ("B", "C", "A"), ("A", "B", "C")]:
            m0, m1 = Ry[l] == 0, Ry[l] == 1
            n_j = int(((Ry[j] == 1) & (Ry[k] == 0) & m0).sum()); n_k = int(((Ry[j] == 0) & (Ry[k] == 1) & m0).sum())
            n_jk = int(((Ry[j] == 1) & (Ry[k] == 1) & m0).sum()); n_0 = int(((Ry[j] == 0) & (Ry[k] == 0) & m0).sum())
            l0, l1 = lor(Ry[j], Ry[k], X, m0), lor(Ry[j], Ry[k], X, m1)
            bs0, bs3 = [], []
            for _ in range(100):
                ds = rng.choice(ud, len(ud)); ii = np.concatenate([np.where(dr == d)[0] for d in ds])
                Xb = X[ii]; yj, yk, yl = Ry[j][ii], Ry[k][ii], Ry[l][ii]
                b0 = lor(yj, yk, Xb, yl == 0); b1 = lor(yj, yk, Xb, yl == 1)
                bs0.append(b0); bs3.append(b1 - b0)
            lo0, hi0 = np.exp(np.nanpercentile(bs0, [5, 95])); lo3, hi3 = np.nanpercentile(bs3, [5, 95])
            obs = n_j + n_k + n_jk
            pos = min(n_k, n_jk) >= 0.05 * obs
            print(f"  2a {j}-{k} | {l}=0: cells {j} only {n_j}, {k} only {n_k}, both {n_jk}, neither {n_0} | "
                  f"OR|Z {np.exp(l0):.2f} [90%: {lo0:.2f}, {hi0:.2f}] | pass {0.67 <= np.exp(l0) <= 1.5 and pos} || "
                  f"three-way {l1 - l0:+.2f} [{lo3:+.2f}, {hi3:+.2f}] pass {abs(l1 - l0) <= 0.3}")
