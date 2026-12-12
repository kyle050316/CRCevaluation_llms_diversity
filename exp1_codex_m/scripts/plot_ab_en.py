"""English versions of the Exp 1 figures (several models; interval coverage) for the write-up.

usage: python -I plot_ab_en.py AB_JSON OUT_DIR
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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans"})
SURF, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
NEW, OLD, FB = "CRC IPW (enriched Z)", "CRC IPW (base Z)", "CRC per-Z fallback (enriched Z)"
NAME = {"Naive (union)": "Naive (union)", "Chapman": "Chapman", "Stratified Chapman": "Stratified Chapman",
        OLD: r"CRC-IPW, base $Z$", NEW: r"CRC-IPW, enriched $Z$", FB: r"CRC full weight$^\dagger$, enriched $Z$"}
COL = {"Naive (union)": MUTED, "Chapman": AQUA, "Stratified Chapman": AQUA, OLD: BLUE, NEW: ORANGE, FB: ORANGE}


def style(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- several models, one shared pi-hat
kge = ["ComplEx-ssl (g)"] + list(d["kge_info"])
fa = full[full.model.isin(kge) & (full.metric == "precision")]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
for ax in axes:
    style(ax)
tp = fa[fa.estimator == NEW].set_index("model").truth.sort_values()
mods = list(tp.index)
xl = ["ComplEx\n(original)" if m == "ComplEx-ssl (g)" else m for m in mods]
ax = axes[0]
x = np.arange(len(mods))
for e, o in {"Stratified Chapman": -0.24, OLD: -0.08, NEW: 0.08}.items():
    r = fa[fa.estimator == e].set_index("model").loc[mods]
    if e == NEW:
        ax.vlines(x + o, r.lo, r.hi, color=COL[e], lw=2, alpha=0.6)
    ax.scatter(x + o, r.est, color=COL[e], s=42, edgecolor=SURF, linewidth=1.3, zorder=3,
               label=NAME[e] + (" (95% bootstrap interval)" if e == NEW else ""))
tg = pd.Series({k: v["precision"] for k, v in d["target"].items()}).loc[mods]
ax.scatter(x + 0.24, tg, color=YELLOW, s=42, edgecolor=SURF, linewidth=1.3, zorder=3,
           label=r"CRC-IPW, enriched $Z$, $\hat\pi$ refitted for each $g$")
ax.scatter(x, tp.loc[mods], marker="_", s=500, color=INK, lw=2.5, zorder=4, label="Truth (complete labels)")
ax.set_xticks(x, xl, color=INK, fontsize=9)
ax.yaxis.grid(True, color=GRID, lw=1)
ax.set_ylabel("precision (%)", color=INK2)
ax.set_title("(a) Precision of eight models", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=2, labelcolor=INK2)
ax.set_ylim(68, 95)
ax = axes[1]
lo_, hi_ = fa.truth.min() - 6, fa.truth.max() + 6
ax.plot([lo_, hi_], [lo_, hi_], color=GRID, lw=1.5)
summ = d["summary_models"]
for e in ["Stratified Chapman", OLD, NEW]:
    r = fa[fa.estimator == e]
    s = summ[e]["precision"]
    ax.scatter(r.truth, r.est, color=COL[e], s=46, edgecolor=SURF, linewidth=1.3, zorder=3,
               label=f"{NAME[e]}: MAE {s['MAE']:.1f}, " + r"$\tau$" + f" = {s['tau']:.2f}")
ax.set_xlim(lo_, hi_); ax.set_ylim(lo_ - 4, hi_)
ax.grid(True, color=GRID, lw=1)
ax.set_xlabel("true precision (%)", color=INK2)
ax.set_ylabel("estimated precision (%)", color=INK2)
ax.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=INK2)
ax.set_title("(b) Estimate against truth (one point per model)", loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/exp1_models.pdf")
fig.savefig(f"{OUT}/exp1_models.png", dpi=150)

# ---------------------------------------------------------------- intervals and their coverage
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.1, 1]})
for ax in axes:
    style(ax)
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
    ax.scatter([r.est], [yv], color=COL[e], s=60, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(r.hi + 0.8, yv, f"{r.est:.1f} [{r.lo:.1f}, {r.hi:.1f}]", va="center", fontsize=8.5, color=INK)
ax.axvline(tr, color=INK, lw=1)
ax.text(tr + 0.4, -0.8, f"truth {tr:.1f}", ha="left", fontsize=9, color=INK)
ax.set_ylim(-1.0, len(order) - 0.5)
ax.set_yticks(yy, [NAME[e] for e in order], color=INK, fontsize=9)
ax.set_xlim(60, 104)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_xlabel(r"precision of $g$ (%)", color=INK2)
ax.set_title("(a) Thick: bootstrap interval; thin: linearized", loc="left", color=INK, fontsize=10.5)
ax = axes[1]
sh = full[full.model.str.startswith("shift") & (full.metric == "precision")].copy()
sh["delta"] = sh.model.str.replace("shift ", "").astype(float)
t = sh[sh.estimator == NEW].sort_values("delta")
ax.plot(t.delta, t.truth, color=INK, lw=2, label="Truth")
for e in [NEW, OLD]:
    t = sh[sh.estimator == e].sort_values("delta")
    ax.fill_between(t.delta, t.lo, t.hi, color=COL[e], alpha=0.18, lw=0)
    ax.plot(t.delta, t.est, color=COL[e], lw=2, label=NAME[e] + " (band: 95% bootstrap)")
t = sh[sh.estimator == "Stratified Chapman"].sort_values("delta")
ax.plot(t.delta, t.est, color=AQUA, lw=2, ls="--", label=NAME["Stratified Chapman"])
ax.grid(True, color=GRID, lw=1)
ax.set_xlabel(r"threshold shift $\delta$ of $g$ (larger = more conservative)", color=INK2)
ax.set_ylabel("precision (%)", color=INK2)
ax.set_title(r"(b) 17 thresholds of $g$, one shared $\hat\pi$", loc="left", color=INK, fontsize=10.5)
ax.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=INK2)
ax = axes[2]
cov = d["coverage"]
show = [NEW, FB, OLD, "Stratified Chapman", "Chapman"]
lab_show = ["CRC-IPW\nenriched Z", "CRC full w.$^\\dagger$\nenriched Z", "CRC-IPW\nbase Z", "Stratified\nChapman", "Chapman"]
x = np.arange(len(show))
pct = [100 * cov[f"{e}|precision|g"]["cover_pct"] for e in show]
lin = [100 * (cov[f"{e}|precision|g"]["cover_lin"] or np.nan) for e in show]
ax.bar(x - 0.2, pct, width=0.38, color=BLUE, edgecolor=SURF, linewidth=2, label="bootstrap interval")
ax.bar(x + 0.2, lin, width=0.38, color=ORANGE, edgecolor=SURF, linewidth=2, label="linearized interval")
for xi, v in zip(x, pct):
    ax.text(xi - 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
for xi, v in zip(x, lin):
    if not np.isnan(v):
        ax.text(xi + 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
ax.axhline(95, color=INK2, lw=1, ls="--")
ax.set_xticks(x, lab_show, color=INK, fontsize=8.5)
ax.set_ylim(0, 108)
ax.yaxis.grid(True, color=GRID, lw=1)
ax.set_ylabel("coverage of the truth (%)", color=INK2)
ax.set_title("(c) Coverage over 100 random halves of the heads", loc="left", color=INK, fontsize=10.5)
ax.legend(frameon=False, loc="center right", fontsize=8.5, labelcolor=INK2)
fig.tight_layout()
fig.savefig(f"{OUT}/exp1_intervals.pdf")
fig.savefig(f"{OUT}/exp1_intervals.png", dpi=150)
print("saved")
