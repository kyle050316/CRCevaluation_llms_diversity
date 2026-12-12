"""Data for the explanatory figures (validation only: uses the truth T).

Writes results/figs/fig_data.json with
  quartiles : by the mean of the two probe scores on T, the share of true edges in A, in B, in neither,
              and the share each builder outputs
  patterns  : capture-pattern mix (both / A only / B only / neither) of all of T and of each builder's true hits
  auc       : AUC of each probe for membership in each list or builder, among T
for the main list pair BXold + LR.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = R.truth()["T"]
A, B = R.load_set("BXold") & T, R.load_set("LR") & T
sets = {"MR": R.load_set("MR") & T, "QM": R.load_set("QM") & T}
builders = {b: R.load_set(b) for b in ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]}
Tl = sorted(T)
sq, sl = R.probe_scores("qwen7"), R.probe_scores("llama8")
vq = np.array([sq[p] for p in Tl]); vl = np.array([sl[p] for p in Tl])
v = (vq + vl) / 2
bins = np.digitize(v, np.quantile(v, [0.25, 0.5, 0.75]))
inA = np.array([p in A for p in Tl]); inB = np.array([p in B for p in Tl])
hit = {b: np.array([p in M for p in Tl]) for b, M in builders.items()}

quart = []
for k in range(4):
    m = bins == k
    quart.append({"inA": float(inA[m].mean()), "inB": float(inB[m].mean()),
                  "neither": float((~inA & ~inB)[m].mean()),
                  **{f"hit_{b}": float(h[m].mean()) for b, h in hit.items()}})


def mix(mask):
    n = mask.sum()
    return {"n": int(n), "both": float((inA & inB & mask).sum() / n), "A_only": float((inA & ~inB & mask).sum() / n),
            "B_only": float((~inA & inB & mask).sum() / n), "neither": float((~inA & ~inB & mask).sum() / n)}


held = set(json.load(open(ROOT / "work/kge/heldout.json"))["heldout"])
patterns = {"T": mix(np.ones(len(Tl), bool)), "T_heldout": mix(np.array([p[0] in held for p in Tl])),
            **{b: mix(h) for b, h in hit.items()}}
auc = {}
for nm, s in [("BXold", A), ("LR", B), *sets.items()] + list(builders.items()):
    y = np.array([p in s for p in Tl])
    auc[nm] = {"qwen7": float(roc_auc_score(y, vq)), "llama8": float(roc_auc_score(y, vl))}
out = ROOT / "results/figs"
out.mkdir(parents=True, exist_ok=True)
json.dump({"quartiles": quart, "patterns": patterns, "auc": auc, "probe_corr": float(np.corrcoef(vq, vl)[0, 1])},
          open(out / "fig_data.json", "w"), indent=1)
print(json.dumps(patterns, indent=1))
