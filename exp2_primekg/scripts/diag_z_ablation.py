"""Validation only (uses the truth T): what each Z variant buys, for two lists A (PubTator random 1/4 or 1/8 of
papers) and B (Llama reads abstracts).

Z variants: LLM probes yes / no  x  held-out pair-level literature (hash buckets 4..7) yes / no.
  OR(A, B | Z)   : exp(coef of B) in logit P(A | B, Z) on T          -> Assumption 2 (lists independent given Z)
  oracle residual: per builder, sum over its captured true hits of 1 / P(A or B | Z), with P fitted on ALL of T
                   (cross-fitted by drug), vs its true hit count      -> Assumption 3 (builder ignorable given Z)
Assumption 3 is the only thing left once pi(Z) is exact, so a large oracle residual means Z misses a factor that
drives both the builder's hits and capture.
usage: python -I diag_z_ablation.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

BUILDERS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
VARIANTS = [("no probe, no held-out lit", [], False), ("probe only", ["qwen7", "llama8"], False),
            ("held-out lit only", [], True), ("probe + held-out lit", ["qwen7", "llama8"], True)]

T = R.truth()["T"]
Tl = sorted(T)
drug = np.array([p[0] for p in Tl])
folds = list(GroupKFold(5).split(Tl, groups=drug))
Ms = {bn: R3.load_set3(bn) for bn in BUILDERS}
B = R3.load_set3("LR") & T
inB = np.array([p in B for p in Tl])
rows = []
for a in ("BXh2", "BXh1"):
    A = R3.load_set3(a) & T
    inA = np.array([p in A for p in Tl])
    cap = (inA | inB).astype(int)
    for lab, probes, held in VARIANTS:
        R.PROBES[:] = probes
        R3.HELDOUT_LIT = held
        X, _, _ = R3.build_X(Tl, (a, "LR"))
        orAB = float(np.exp(LogisticRegression(C=10.0, max_iter=5000)
                            .fit(np.column_stack([inB, X]), inA).coef_[0][0]))
        pi = np.zeros(len(Tl))
        for tr, te in folds:
            pi[te] = LogisticRegression(C=0.5, max_iter=3000).fit(X[tr], cap[tr]).predict_proba(X[te])[:, 1]
        pi = np.clip(pi, 0.05, 1)
        r = {"A": a, "Z": lab, "OR(A,B|Z)": orAB}
        for bn in BUILDERS:
            hit = np.array([p in Ms[bn] for p in Tl])
            r[bn] = float(np.sum(hit * cap / pi) / hit.sum() - 1) * 100
        rows.append(r)
        print(r, flush=True)
df = pd.DataFrame(rows)
df["LLM"] = df[["Q14", "Q14W", "L8M"]].mean(axis=1); df["RotatE"] = df[["KR5", "KR10", "KR25"]].mean(axis=1)
pd.set_option("display.width", 200)
print(df.round(1).to_string(index=False))
df.to_csv(R3.ROOT / "results/z_ablation_oracle.csv", index=False)
