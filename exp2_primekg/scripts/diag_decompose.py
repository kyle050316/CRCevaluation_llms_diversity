"""Decompose the RotatE underestimate (validation only: uses T).

Capture probability pi(Z) of a true edge under five definitions, each cross-fitted by drug:
  crc_lr   : what we use. Multinomial logistic on observed patterns; pi = q12 / (q1 q2).
  crc_gbm  : same target, gradient boosting (is it a fitting problem?)
  indep    : 1 - (1 - P(A|Z)) (1 - P(B|Z)), with P(A|Z), P(B|Z) fitted on ALL of T (oracle margins, independence assumed)
  true     : P(A or B | Z), fitted on all of T (oracle, no independence assumption)
  actual   : 1{captured}  (the builder's own hits; what an exact pi would have to average to)
For each builder: mean pi over its true hits, and the IPW count of its true hits sum_{captured hits} 1/pi vs the truth.
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = R.truth()["T"]
A, B = R.load_set("BXold") & T, R.load_set("LR") & T
Tl = sorted(T)
inA = np.array([p in A for p in Tl]); inB = np.array([p in B for p in Tl]); obs = inA | inB
pat = np.where(inA & ~inB, 0, np.where(~inA & inB, 1, 2))
R.PROBES[:] = ["qwen7", "llama8"]
X, _, _ = R.featurize(Tl, False)
drug = np.array([p[0] for p in Tl])
folds = list(GroupKFold(5).split(X, groups=drug))


def xfit(make, y, mask, proba_cols):
    out = np.zeros((len(y), proba_cols))
    for tr, te in folds:
        tr = tr[mask[tr]]
        m = make().fit(X[tr], y[tr])
        pr = m.predict_proba(X[te]); full = np.zeros((len(te), proba_cols)); full[:, m.classes_] = pr
        out[te] = full
    return out


LR = lambda: LogisticRegression(C=0.5, max_iter=3000)
GB = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
PI = {}
for nm, mk in [("crc_lr", LR), ("crc_gbm", GB)]:
    S = xfit(mk, pat, obs, 3)
    q1, q2, q12 = S[:, 0] + S[:, 2], S[:, 1] + S[:, 2], S[:, 2]
    PI[nm] = np.clip(q12 / np.maximum(q1 * q2, 1e-12), 0.05, 1)
    if nm == "crc_lr":
        cA_given_B, cB_given_A = q12 / q2, q12 / q1  # what CRC uses as P(A|Z), P(B|Z)
everything = np.ones(len(Tl), bool)
pA = xfit(LR, inA.astype(int), everything, 2)[:, 1]
pB = xfit(LR, inB.astype(int), everything, 2)[:, 1]
PI["indep"] = 1 - (1 - pA) * (1 - pB)
PI["true"] = xfit(LR, obs.astype(int), everything, 2)[:, 1]
print("all true edges: actual capture %.3f" % obs.mean(), {k: round(float(v.mean()), 3) for k, v in PI.items()})
print("CRC's implied P(A|Z) %.3f vs oracle %.3f vs actual %.3f;  P(B|Z) %.3f vs %.3f vs %.3f" % (
    cA_given_B.mean(), pA.mean(), inA.mean(), cB_given_A.mean(), pB.mean(), inB.mean()))
held = set(json.load(open(ROOT / "work/kge/heldout.json"))["heldout"])
rows = []
print(f"\n{'builder':7s} {'true':>5s} {'actual':>7s} " + " ".join(f"{k:>16s}" for k in PI))
for b in ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]:
    M = R.load_set(b); h = np.array([p in M for p in Tl]); n = h.sum()
    cells = []
    for k, v in PI.items():
        tp = (1 / v[h & obs]).sum()
        cells.append(f"{v[h].mean():.3f} ({tp / n - 1:+5.1%})")
    print(f"{b:7s} {n:5d} {obs[h].mean():7.3f} " + " ".join(f"{c:>16s}" for c in cells))
# the new edges: RotatE true hits outside both lists
M = R.load_set("KR25"); h = np.array([p in M for p in Tl])
print("\nRotatE-25 true hits missed by both lists (n=%d): mean pi " % (h & ~obs).sum(),
      {k: round(float(v[h & ~obs].mean()), 3) for k, v in PI.items()})
# structural zeros: drugs with no edge at all in A (first literature after the cut-off)
drugA = {p[0] for p in A}
noA = np.array([p[0] not in drugA for p in Tl])
print("\nedges of drugs absent from A: %d of %d T edges; share of RotatE-25 true hits %.2f, of its missed hits %.2f" % (
    noA.sum(), len(Tl), noA[h].mean(), noA[h & ~obs].mean()))
print("  among them actual P(A)=%.3f, CRC-implied P(A|Z)=%.3f, crc pi=%.3f, actual capture=%.3f" % (
    inA[noA].mean(), cA_given_B[noA].mean(), PI["crc_lr"][noA].mean(), obs[noA].mean()))
print("  other drugs:  actual P(A)=%.3f, CRC-implied P(A|Z)=%.3f, crc pi=%.3f, actual capture=%.3f" % (
    inA[~noA].mean(), cA_given_B[~noA].mean(), PI["crc_lr"][~noA].mean(), obs[~noA].mean()))
