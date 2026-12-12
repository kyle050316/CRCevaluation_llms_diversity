"""Evaluation of g from two verified lists vs. the full-label truth, for every estimator.

(a) precision / recall / accuracy at g's own threshold
(b) the whole precision-recall curve: g's per-relation thresholds shifted by delta (one fitted nuisance, many models)
(c) precision per relation
Estimators: union (count what the lists found), Chapman, Chapman stratified by relation, and CRC (IPW, full weight,
full weight -> IPW per Z) with the old Z and with the enriched, label-free Z.  The nuisance is fitted once (shared),
so the same weights evaluate every thresholded model.

usage: python -I eval_compare.py WORK_DIR LINKED_PKL POP_JSON SCORE_DIR OUT_PREFIX A B
"""
import json
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402
import zfeat  # noqa: E402

WORK, PKL, POP, SCORES, OUT, A, B = sys.argv[1:8]
items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
y = items.label.values == 1
R1, R2 = items[f"R_{A}"].values.astype(float), items[f"R_{B}"].values.astype(float)
obs = (R1 + R2) > 0
pattern = np.where((R1 * R2) == 1, 2, np.where(R1 == 1, 0, 1))
heads, n = items.h.values, len(items)
X_old, X_new, groups_used = zfeat.build(items, A, B, POP, SCORES)

# ---- per-item weights on observed items for every estimator (0 elsewhere) -------------------------------
W = {}
W["Naive (union)"] = obs.astype(float)
W["Chapman (no Z)"] = obs * crc.chapman_factor(R1[obs], R2[obs])
cnt = pd.Series(items.r.values[obs]).value_counts()
small = set(cnt[cnt < 30].index)
st = np.array([("_pooled" if x in small else x) for x in items.r.values])
w_sc = np.zeros(n)
for v in np.unique(st[obs]):
    m = obs & (st == v)
    w_sc[m] = crc.chapman_factor(R1[m], R2[m])
W["Chapman (stratified by relation)"] = w_sc
for tag, X in [("base Z", X_old), ("enriched Z", X_new)]:
    s = crc.crossfit_q(X, pattern, heads, obs, obs, 5, C="cv", seed=0)
    wt = crc.weights(R1[obs], R2[obs], s[obs])
    for key, lab in [("ipw", "IPW"), ("dr", "full weight"), ("dr_fb_z", "per-Z fallback")]:
        w = np.zeros(n)
        w[obs] = wt[key]
        W[f"CRC {lab} ({tag})"] = w
    print(tag, "negative-w11 share", round(float(wt["neg_profile"].mean()), 3), flush=True)

# ---- (a) at g's own threshold ------------------------------------------------------------------------
g = items.g.values.astype(float)
K, D, TP = y.sum(), g.sum(), (g * y).sum()
truth = dict(precision=100 * TP / D, recall=100 * TP / K, accuracy=100 * (1 - (D + K - 2 * TP) / n))
rowsA = []
for name, w in W.items():
    tp, N = (w * g).sum(), w.sum()
    _, se_p = crc.cluster_se_ratio(w * g, g, heads)
    _, se_r = crc.cluster_se_ratio(w * g, w, heads)
    _, se_a = crc.cluster_se_total(w - 2 * w * g, heads)
    rowsA.append(dict(estimator=name, precision=100 * tp / D, recall=100 * tp / N,
                      accuracy=100 * (1 - (D + N - 2 * tp) / n), se_precision=100 * se_p, se_recall=100 * se_r,
                      se_accuracy=100 * se_a / n, N_hat=N, TP_hat=tp))
va = pd.read_pickle(f"{WORK}/valid_pool_scored.pkl")
thr = items.groupby("r").thr_s_fwd.first()
glob = float(np.median(thr))
vthr = va.r.map(thr).fillna(glob).values
pv = (va.s_fwd.values >= vthr).astype(float)
vy = va.label.values.astype(float)
dev = dict(precision=100 * (pv * vy).sum() / pv.sum(), recall=100 * (pv * vy).sum() / vy.sum(),
           accuracy=100 * (pv == vy).mean())
A_df = pd.DataFrame(rowsA)

# ---- (b) precision-recall curve over shifted thresholds -----------------------------------------------
deltas = np.round(np.arange(-4, 4.01, 0.5), 2)
thr_i = items.thr_s_fwd.values
rowsB = []
for d in deltas:
    gd = (items.s_fwd.values >= thr_i + d).astype(float)
    Dd, TPd = gd.sum(), (gd * y).sum()
    vpd = (va.s_fwd.values >= vthr + d).astype(float)
    row = dict(delta=d, D=Dd, true_precision=100 * TPd / Dd, true_recall=100 * TPd / K,
               dev_precision=100 * (vpd * vy).sum() / vpd.sum(), dev_recall=100 * (vpd * vy).sum() / vy.sum())
    for name, w in W.items():
        tp = (w * gd).sum()
        row[f"{name}|precision"] = 100 * tp / Dd
        row[f"{name}|recall"] = 100 * tp / w.sum()
    rowsB.append(row)
B_df = pd.DataFrame(rowsB)

# ---- (c) per relation ----------------------------------------------------------------------------------
rel_rows = []
for r_, m in items.groupby("r").groups.items():
    m = np.asarray(m)
    Dr = g[m].sum()
    if Dr < 100:
        continue
    row = dict(r=r_, D=Dr, truth=100 * (g[m] * y[m]).sum() / Dr)
    for name, w in W.items():
        row[name] = 100 * (w[m] * g[m]).sum() / Dr
    rel_rows.append(row)
C_df = pd.DataFrame(rel_rows)

res = dict(pair=f"{A}+{B}", groups_used=groups_used, truth=truth, dev_set=dev, at_threshold=A_df.to_dict("records"),
           pr_curve=B_df.to_dict("records"), per_relation=C_df.to_dict("records"))
summ = {}
for name in W:
    summ[name] = dict(
        pr_curve_MAE_precision=float((B_df[f"{name}|precision"] - B_df.true_precision).abs().mean()),
        pr_curve_MAE_recall=float((B_df[f"{name}|recall"] - B_df.true_recall).abs().mean()),
        per_relation_MAE=float((C_df[name] - C_df.truth).abs().mean()),
        per_relation_D_weighted_MAE=float(((C_df[name] - C_df.truth).abs() * C_df.D).sum() / C_df.D.sum()))
summ["validation set (extra labels)"] = dict(
    pr_curve_MAE_precision=float((B_df.dev_precision - B_df.true_precision).abs().mean()),
    pr_curve_MAE_recall=float((B_df.dev_recall - B_df.true_recall).abs().mean()))
res["summary"] = summ
json.dump(res, open(f"{OUT}.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
print("truth", {k: round(v, 2) for k, v in truth.items()}, " dev set", {k: round(v, 2) for k, v in dev.items()})
print(A_df.round(2).to_string(index=False))
print(pd.DataFrame(summ).T.round(2).to_string())

# ---- figure --------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": ["PingFang SC", "Arial Unicode MS"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, MUTED, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#b9b8b2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLOR = {"Naive (union)": MUTED, "Chapman (no Z)": AQUA, "Chapman (stratified by relation)": AQUA}
for nm in W:
    if nm.startswith("CRC"):
        COLOR[nm] = ORANGE if "enriched Z" in nm else BLUE


def style(ax):
    ax.set_facecolor(SURF)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


fig = plt.figure(figsize=(17, 11.5), facecolor=SURF)
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.38, wspace=0.08)
names = list(W)
yy = np.arange(len(names))[::-1]
for j, met in enumerate(["precision", "recall", "accuracy"]):
    ax = fig.add_subplot(gs[0, j])
    style(ax)
    for yv, nm in zip(yy, names):
        r = A_df.set_index("estimator").loc[nm]
        ax.errorbar(r[met], yv, xerr=1.96 * r[f"se_{met}"], fmt="o", ms=8, color=COLOR[nm], mec=SURF, mew=2,
                    elinewidth=2, capsize=0, zorder=3)
        ax.text(r[met], yv + 0.32, f"{r[met]:.1f}", ha="center", color=INK, fontsize=8.5)
    ax.axvline(truth[met], color=INK, lw=1)
    ax.axvline(dev[met], color=MUTED, lw=1, ls=(0, (1, 2)))
    lo = min(A_df[met].min(), truth[met], dev[met]) - 4
    hi = max(A_df[met].max(), truth[met], dev[met]) + 4
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, len(names) - 0.2)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_yticks(yy, names if j == 0 else [""] * len(names), color=INK)
    ax.set_title(f"({'abc'[j]}) {met}: solid line = full-label truth {truth[met]:.1f}%", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("% (dot = estimate, bar = linearized 95% interval)", color=INK2, fontsize=9)
ax.text(dev["accuracy"], -0.65, "dotted = validation set", color=MUTED, fontsize=8.5, ha="center")

ax = fig.add_subplot(gs[1, 0:2])
style(ax)
ax.plot(B_df.true_recall, B_df.true_precision, color=INK, lw=2.5, marker="o", ms=6, mec=SURF, mew=1.5,
        label="truth (full labels)", zorder=5)
for nm, ls in [("Naive (union)", "-"), ("Chapman (stratified by relation)", "-"), ("CRC IPW (base Z)", "-"),
              ("CRC IPW (enriched Z)", "-")]:
    ax.plot(B_df[f"{nm}|recall"], B_df[f"{nm}|precision"], color=COLOR[nm], lw=2, ls=ls, marker="o", ms=5,
            mec=SURF, mew=1.5, label=nm, zorder=4)
i0 = int(np.argmin(np.abs(B_df.delta.values)))
ax.scatter([B_df.true_recall[i0]], [B_df.true_precision[i0]], s=160, facecolor="none", edgecolor=INK, lw=1.5,
           zorder=6)
ax.annotate("default threshold of g", (B_df.true_recall[i0], B_df.true_precision[i0]), xytext=(12, 10),
            textcoords="offset points", color=INK2, fontsize=9)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("recall (%)", color=INK2); ax.set_ylabel("precision (%)", color=INK2)
ax.set_title("(d) Precision-recall curve from varying the threshold of g: one point per model, all sharing the same lists and weights",
             loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, labelcolor=INK2)

ax = fig.add_subplot(gs[1, 2])
style(ax)
lim = (min(C_df.truth.min(), C_df[["CRC IPW (base Z)", "CRC IPW (enriched Z)"]].min().min()) - 5, 101)
ax.plot(lim, lim, color=REF, lw=1)
for nm in ["Chapman (stratified by relation)", "CRC IPW (base Z)", "CRC IPW (enriched Z)"]:
    mae = summ[nm]["per_relation_MAE"]
    ax.scatter(C_df.truth, C_df[nm], s=C_df.D / C_df.D.max() * 260 + 25, color=COLOR[nm], alpha=0.85,
               edgecolor=SURF, linewidth=1.5, label=f"{nm}, mean error {mae:.1f}", zorder=3)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("true precision (%)", color=INK2); ax.set_ylabel("estimated precision (%)", color=INK2)
ax.set_title(f"(e) By relation ({len(C_df)} relations; larger dot = more predictions by g)", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="upper left", labelcolor=INK2, fontsize=8.5)
ZH = {"qtext": "Qwen intro-only", "qmem": "Qwen memory-only", "llmall": "merged LLM", "struct": "rule list", "qwen": "Qwen",
      "llama": "Llama"}
fig.suptitle(f"Estimates from two lists ({ZH.get(A, A)} + {ZH.get(B, B)}) vs truth from full labels", x=0.01, ha="left",
             color=INK, fontsize=14)
fig.savefig(f"{OUT}.png", dpi=140, facecolor=SURF, bbox_inches="tight")
