"""Test the human + AI formulation on the fully labelled CoDEx-M pool (10,311 true + 10,311 false candidates).

AI    = merged LLM nominations (any of 6 lists; true or false), f = Llama Yes/No judge logit, seen only where A = 1.
Human = rule-list nominations (true or false) with their true labels.
Z     = label-free covariates computable for every candidate and not taken from either list or the AI score
        (base design, g score, Wikidata popularity).

Reports: the two assumptions checked directly, and the estimators
  E1 proposed (Y-only Assumption 1, f bins for the AI-only group)
  E2 oracle Y on the AI list (isolates Assumption 1)
  E3 Z-extended: a(Y, Z) from the human list, P(Y | f, Z) from 11, cross-fitted by head entity.
usage: python -I human_ai_codex.py PKL POP SCORES OUT_JSON
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zfeat  # noqa: E402
from human_ai import estimate, odds_ratio  # noqa: E402

PKL, POP, SCORES, OUT = sys.argv[1:5]
it = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
Y = it.label.values.astype(int)
A = ((it.R_llmall + it.W_llmall) > 0).astype(int).values
H = ((it.R_struct + it.W_struct) > 0).astype(int).values
sc = pd.read_json(f"{SCORES}/llama_scores.jsonl", lines=True).set_index("i").loc[np.arange(len(it))]
f = (sc.j_lp_yes - sc.j_lp_no).clip(-20, 20).values
X_old, X_new, groups = zfeat.build(it, "llmall", "struct", POP, "/nonexistent")   # no LLM score groups in Z
Z = X_new
heads = it.h.values
vis = (A + H) > 0
out = {}

# ---------------- truth and counts
out["counts"] = {f"Y={y}": {p: int(((A == a_) & (H == h_) & (Y == y)).sum())
                            for p, (a_, h_) in {"11": (1, 1), "10": (1, 0), "01": (0, 1), "00": (0, 0)}.items()}
                 for y in (0, 1)}
d = (f > 0).astype(int)                  # AI's decision on items it found
truth = dict(N1=int(Y.sum()), N0=int((1 - Y).sum()), mu=float(Y.mean()), ai_prec=float(Y[A == 1].mean()),
             ai_dec_prec=float(Y[(A == 1) & (d == 1)].mean()),
             ai_recall=float(((A == 1) & (d == 1) & (Y == 1)).sum() / Y.sum()))
out["truth"] = truth

# ---------------- Assumption 1: A indep H given Y
out["A1_OR_given_Y"] = {f"Y={y}": float(odds_ratio(A, H, Y == y)) for y in (0, 1)}
# ---------------- Assumption 2: within A = 1, Y indep H given f
qb = np.quantile(f[A == 1], np.linspace(0, 1, 11)[1:-1])
fb = np.where(A == 1, np.searchsorted(qb, f), -1)
rows = []
for b in range(10):
    c = (A == 1) & (fb == b)
    rows.append(dict(bin=b, n=int(c.sum()), share_H=float(H[c].mean()), pY_11=float(Y[c & (H == 1)].mean()),
                     pY_10=float(Y[c & (H == 0)].mean())))
out["A2_by_fbin"] = rows
num = sum(((A == 1) & (H == 0) & (fb == b)).sum() * Y[(A == 1) & (H == 1) & (fb == b)].mean() for b in range(10))
out["A2_imputed_vs_true_pY_10"] = [float(num / ((A == 1) & (H == 0)).sum()), float(Y[(A == 1) & (H == 0)].mean())]


def summarize(N1, N0):
    return dict(N1=float(N1), N0=float(N0), mu=float(N1 / (N1 + N0)), N1_relbias_pct=float(100 * (N1 / truth["N1"] - 1)),
                N0_relbias_pct=float(100 * (N0 / truth["N0"] - 1)))


e1 = estimate(A, H, Y, fb)
out["E1_proposed"] = summarize(e1["N"][1], e1["N"][0])
p1 = sum(((A == 1) & (fb == b)).sum() * Y[(A == 1) & (H == 1) & (fb == b)].mean() for b in range(10)) / A.sum()
out["E1_proposed"]["ai_prec"] = float(p1)
dec = sum(((A == 1) & (fb == b) & (d == 1)).sum() * Y[(A == 1) & (H == 1) & (fb == b) & (d == 1)].mean()
          for b in range(10) if ((A == 1) & (H == 1) & (fb == b) & (d == 1)).any())
out["E1_proposed"]["ai_recall"] = float(dec / (e1["N"][1] or np.nan))
e2 = estimate(A, H, Y, np.where(A == 1, Y, -1))
out["E2_oracle_Y_on_AI_list"] = summarize(e2["N"][1], e2["N"][0])

# ---------------- E3: Z-extended version, cross-fitted by head entity
def run_z(Z, tag):
    gkf = GroupKFold(n_splits=5)
    idx = np.flatnonzero(vis)
    aY = np.full(len(it), np.nan)       # a(y, Z) evaluated at y = 0 and 1
    a1, a0 = np.full(len(it), np.nan), np.full(len(it), np.nan)
    r1 = np.full(len(it), np.nan)       # P(Y = 1 | f, Z, A = 1)
    for tr, te in gkf.split(idx, groups=heads[idx]):
        tr, te = idx[tr], idx[te]
        hh = tr[H[tr] == 1]
        Xa = np.column_stack([Z[hh], Y[hh], Y[hh][:, None] * Z[hh]])
        ma = LogisticRegressionCV(Cs=8, cv=5, scoring="neg_log_loss", max_iter=3000).fit(Xa, A[hh])
        for yv, arr in [(1, a1), (0, a0)]:
            yy = np.full(len(te), yv)
            arr[te] = ma.predict_proba(np.column_stack([Z[te], yy, yy[:, None] * Z[te]]))[:, 1]
        t11 = tr[(A[tr] == 1) & (H[tr] == 1)]
        Xr = lambda rows: np.column_stack([Z[rows], f[rows], f[rows] ** 2])  # noqa: E731
        mr = LogisticRegression(C=1.0, max_iter=2000).fit(Xr(t11), Y[t11])
        ta = te[A[te] == 1]
        r1[ta] = mr.predict_proba(Xr(ta))[:, 1]
    ai = A == 1
    a1c, a0c = np.clip(a1, 0.02, 1), np.clip(a0, 0.02, 1)
    N1z = float((r1[ai] / a1c[ai]).sum())
    N0z = float(((1 - r1[ai]) / a0c[ai]).sum())
    out[f"E3_{tag}"] = summarize(N1z, N0z)
    out[f"E3_{tag}"]["ai_prec"] = float(r1[ai].mean())
    # oracle Y with Z: isolates the Z-conditional Assumption 1
    out[f"E3_{tag}_oracle_Y"] = summarize(float((Y[ai] / a1c[ai]).sum()), float(((1 - Y[ai]) / a0c[ai]).sum()))
    # Z-conditional Assumption 2 check: within A = 1, does H still predict Y once f and Z are in?
    res = []
    for tr, te in gkf.split(np.flatnonzero(ai), groups=heads[ai]):
        rows_ = np.flatnonzero(ai)
        tr, te = rows_[tr], rows_[te]
        Xh = lambda rr: np.column_stack([Z[rr], f[rr], f[rr] ** 2])  # noqa: E731
        m0 = LogisticRegression(C=1.0, max_iter=2000).fit(Xh(tr[H[tr] == 1]), Y[tr[H[tr] == 1]])
        res.append(pd.DataFrame(dict(H=H[te], Y=Y[te], p=m0.predict_proba(Xh(te))[:, 1])))
    res = pd.concat(res)
    out[f"A2_check_{tag}"] = {"pred_from_11_on_10": float(res[res.H == 0].p.mean()), "true_10": float(res[res.H == 0].Y.mean()),
                         "pred_from_11_on_11": float(res[res.H == 1].p.mean()), "true_11": float(res[res.H == 1].Y.mean())}
    

run_z(Z, "Z_no_AI_score")
_, Z_full, _ = zfeat.build(it, "llmall", "struct", POP, SCORES)   # adds Llama/Qwen scores for every candidate
run_z(Z_full, "Z_with_AI_score_everywhere")
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
