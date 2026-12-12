"""Figures for experiments A (several models) and B (bootstrap intervals and their coverage).

usage: python -I plot_ab.py AB_JSON OUT_PREFIX
"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

J, OUT = sys.argv[1:3]
d = json.load(open(J))
full = pd.DataFrame(d["full"])
plt.rcParams.update({"font.family": ["PingFang SC", "Arial Unicode MS"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
NEW, OLD, FB = "CRC IPW (enriched Z)", "CRC IPW (base Z)", "CRC per-Z fallback (enriched Z)"
COL = {"Naive (union)": MUTED, "Chapman": AQUA, "Stratified Chapman": AQUA, OLD: BLUE, NEW: ORANGE, FB: ORANGE}


def style(ax):
    ax.set_facecolor(SURF)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_axisbelow(True)


# ================================================================ Figure B
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=SURF, gridspec_kw={"width_ratios": [1.05, 1.1, 1]})
for ax in axes:
    style(ax)
# (a) default g: bootstrap percentile interval vs linearized interval
ax = axes[0]
order = ["Naive (union)", "Chapman", "Stratified Chapman", OLD, NEW, FB]
q = full[(full.model == "ComplEx-ssl (g)") & (full.metric == "precision")].set_index("estimator")
yy = np.arange(len(order))[::-1]
tr = q.truth.iloc[0]
for yv, e in zip(yy, order):
    r = q.loc[e]
    ax.plot([r.lo, r.hi], [yv, yv], color=COL[e], lw=5, alpha=0.35, solid_capstyle="round")
    if e in d["linearized_se"]:
        s = d["linearized_se"][e]["precision"]
        ax.plot([r.est - 1.96 * s, r.est + 1.96 * s], [yv - 0.22, yv - 0.22], color=COL[e], lw=1.6)
    ax.scatter([r.est], [yv], color=COL[e], s=70, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(r.hi + 0.8, yv, f"{r.est:.1f}  [{r.lo:.1f}, {r.hi:.1f}]", va="center", fontsize=9, color=INK)
ax.axvline(tr, color=INK, lw=1)
ax.text(tr + 0.4, -0.75, f"truth {tr:.1f}", ha="left", fontsize=9, color=INK)
ax.set_ylim(-0.95, len(order) - 0.5)
ax.set_yticks(yy, order, color=INK)
ax.set_xlim(60, 102)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_xlabel("precision of g (%)", color=INK2)
ax.set_title("(a) Thick: bootstrap interval (π refit in each replicate)\n     thin: linearized interval", loc="left", color=INK, fontsize=11)
# (b) precision along the threshold family, with bootstrap bands
ax = axes[1]
sh = full[full.model.str.startswith("shift") & (full.metric == "precision")].copy()
sh["delta"] = sh.model.str.replace("shift ", "").astype(float)
t = sh[sh.estimator == NEW].sort_values("delta")
ax.plot(t.delta, t.truth, color=INK, lw=2, label="truth (full labels)")
for e, lab in [(NEW, "CRC IPW, enriched Z"), (OLD, "CRC IPW, base Z")]:
    t = sh[sh.estimator == e].sort_values("delta")
    ax.fill_between(t.delta, t.lo, t.hi, color=COL[e], alpha=0.18, lw=0)
    ax.plot(t.delta, t.est, color=COL[e], lw=2, label=f"{lab} (band: 95% bootstrap interval)")
t = sh[sh.estimator == "Stratified Chapman"].sort_values("delta")
ax.plot(t.delta, t.est, color=AQUA, lw=2, ls="--", label="Stratified Chapman")
ax.grid(True, color=GRID, lw=1)
ax.set_xlabel("threshold shift δ of g (larger = more conservative)", color=INK2)
ax.set_ylabel("precision (%)", color=INK2)
ax.set_title(r"(b) One $\hat{\pi}$ evaluates 17 thresholds", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, labelcolor=INK2)
# (c) coverage over random halves
ax = axes[2]
cov = d["coverage"]
show = [NEW, FB, OLD, "Stratified Chapman", "Chapman"]
lab_show = ["CRC IPW\nenriched Z", "per-Z fallback\nenriched Z", "CRC IPW\nbase Z", "Stratified\nChapman", "Chapman"]
x = np.arange(len(show))
pct = [100 * cov[f"{e}|precision|g"]["cover_pct"] for e in show]
lin = [100 * (cov[f"{e}|precision|g"]["cover_lin"] or np.nan) for e in show]
ax.bar(x - 0.2, pct, width=0.38, color=BLUE, edgecolor=SURF, linewidth=2, label="bootstrap interval")
ax.bar(x + 0.2, lin, width=0.38, color=ORANGE, edgecolor=SURF, linewidth=2, label="linearized interval")
for xi, v in zip(x, pct):
    ax.text(xi - 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
for xi, v in zip(x, lin):
    if not np.isnan(v):
        ax.text(xi + 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
ax.axhline(95, color=INK2, lw=1, ls="--")
ax.text(len(show) - 0.5, 96.5, "95%", ha="right", fontsize=9, color=INK2)
ax.set_xticks(x, lab_show, color=INK)
ax.set_ylim(0, 108)
ax.yaxis.grid(True, color=GRID, lw=1)
ax.set_ylabel("intervals covering the truth (%)", color=INK2)
ax.set_title("(c) Coverage over 100 random halves of the head entities", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="center right", fontsize=9, labelcolor=INK2)
fig.suptitle("Check B: can the intervals be trusted? (merged LLM list + rule list)", x=0.01, ha="left", color=INK, fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}_B.png", dpi=150, facecolor=SURF)

# ================================================================ Figure A
kge = ["ComplEx-ssl (g)"] + list(d["kge_info"])
fa = full[full.model.isin(kge)]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.35, 1.35, 1]})
for ax in axes:
    style(ax)
tp = fa[(fa.metric == "precision") & (fa.estimator == NEW)].set_index("model").truth.sort_values()
mods = list(tp.index)
xl = ["original g\n(ssl)" if m == "ComplEx-ssl (g)" else m for m in mods]
for ax, met in zip(axes[:2], ["precision", "recall"]):
    q = fa[fa.metric == met]
    x = np.arange(len(mods))
    off = {"Stratified Chapman": -0.24, OLD: -0.08, NEW: 0.08}
    for e, o in off.items():
        r = q[q.estimator == e].set_index("model").loc[mods]
        if e == NEW:
            ax.vlines(x + o, r.lo, r.hi, color=COL[e], lw=2, alpha=0.6)
        ax.scatter(x + o, r.est, color=COL[e], s=46, edgecolor=SURF, linewidth=1.5, zorder=3,
                   label={NEW: r"CRC IPW, enriched Z (shared $\hat{\pi}$; bars = interval)", OLD: r"CRC IPW, base Z (shared $\hat{\pi}$)",
                          "Stratified Chapman": "Stratified Chapman"}[e])
    if met == "precision":
        tg = pd.Series({k: v["precision"] for k, v in d["target"].items()}).loc[mods]
        ax.scatter(x + 0.24, tg, color=YELLOW, s=46, edgecolor=SURF, linewidth=1.5, zorder=3,
                   label=r"CRC IPW, enriched Z (per-model $\hat{\pi}$)")
    tv = q[q.estimator == NEW].set_index("model").loc[mods].truth
    ax.scatter(x, tv, marker="_", s=600, color=INK, lw=2.5, zorder=4, label="truth (full labels)")
    ax.set_xticks(x, xl, color=INK, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_ylabel(f"{met} (%)", color=INK2)
    ax.set_title(f"({'a' if met == 'precision' else 'b'}) {met} of each model", loc="left", color=INK, fontsize=11)
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=9, labelcolor=INK2)
ax = axes[2]
q = fa[(fa.metric == "precision")]
lo_, hi_ = q.truth.min() - 6, q.truth.max() + 6
ax.plot([lo_, hi_], [lo_, hi_], color=GRID, lw=1.5)
for e in ["Stratified Chapman", OLD, NEW]:
    r = q[q.estimator == e]
    ax.scatter(r.truth, r.est, color=COL[e], s=50, edgecolor=SURF, linewidth=1.5, zorder=3)
ax.set_xlim(lo_, hi_)
ax.set_ylim(lo_ - 4, hi_)
ax.grid(True, color=GRID, lw=1)
ax.set_xlabel("true precision (%)", color=INK2)
ax.set_ylabel("estimated precision (%)", color=INK2)
summ = d["summary_models"]
txt = "\n".join(f"{nm}: mean error {summ[e]['precision']['MAE']:.1f}, Kendall τ {summ[e]['precision']['tau']:.2f}"
                for e, nm in [(NEW, "enriched Z"), (OLD, "base Z"), ("Stratified Chapman", "Stratified Chapman")])
ax.text(0.97, 0.03, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=9, color=INK)
ax.set_title("(c) Estimate vs truth (one point per model)", loc="left", color=INK, fontsize=11)
fig.suptitle(r"Check A: one set of lists and one $\hat{\pi}$ evaluate many different models", x=0.01, ha="left", color=INK, fontsize=14)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(f"{OUT}_A.png", dpi=150, facecolor=SURF)
print("saved", f"{OUT}_A.png", f"{OUT}_B.png")
