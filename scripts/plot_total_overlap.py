"""Figure for the total-overlap check (data/total_overlap_check.json from diagnose_total_overlap.py).
With the argument claude: data/total_overlap_check_claude.json -> figures/total_overlap_claude.png.
  figures/total_overlap.png  columns = pair x type mapping; rows = N^cap estimate / truth, share of sub-runs at or
                             below the truth, J_inf estimate / truth. Every call is its own list (K = B).
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
METHODS = [("chaosharedB", "#2a78d6", "-", "shared-species lower bound (Chao-type)", True),
           ("directB", "#eda100", "--", "direct (ours): (s + A)(s + D) / s", True),
           ("ieB", "#eb6834", "-", "inclusion-exclusion of Chao bounds (protocol)", True),
           ("obs", "#8c8b86", ":", "observed shared types", False)]
TN = {"_thr08": "dist < 0.08", "_thr12": "dist < 0.12", "_thr20": "dist < 0.20", "_thr25": "dist < 0.25"}
SUF = "_claude" if sys.argv[1:] == ["claude"] else ""
SHOW = ((("claude", "_thr12"), ("claude", "_thr20"), ("claude", "_thr25")) if SUF else
        (("gpt", "_thr12"), ("gpt", "_thr20"), ("qwen", "_thr12"), ("qwen", "_thr20")))
ROWS = (("cap", "ratio_med", "shared types: estimate / truth", (-0.5, 2.5)),
        ("cap", "share_below", "share of sub-runs at or below truth", (0, 1.05)),
        ("J", "ratio_med", "J_inf: estimate / truth", (0, 3)))

res = {(r["kind"], r["mapping"]): r for r in json.load(open(f"data/total_overlap_check{SUF}.json"))}
cols = [res[k] for k in SHOW if k in res]
fig, axs = plt.subplots(len(ROWS), len(cols), figsize=(3.6 * len(cols), 9.4), squeeze=False)
for j, r in enumerate(cols):
    x = [b["B"] for b in r["budgets"]]
    for i, (q, stat, ylab, ylim) in enumerate(ROWS):
        ax = axs[i, j]
        ax.axhline(1, color=INK, lw=1, ls="--")
        for m, col, ls, lab, band in METHODS:
            e = [b["est"][m][q] for b in r["budgets"]]
            if band and stat == "ratio_med" and q == "cap":
                ax.fill_between(x, [np.clip(v["ratio_q10"], *ylim) for v in e],
                                [np.clip(v["ratio_q90"], *ylim) for v in e], color=col, alpha=0.10, lw=0)
            ax.plot(x, [np.clip(v[stat], *ylim) for v in e], color=col, ls=ls, lw=1.8, marker="o", ms=3, label=lab)
        ax.set_ylim(*ylim)
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7.5); ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if i == 0:
            t = r["truth"]
            ax.set_title(f"{r['pair'].split(', Q1')[0]}, {TN[r['mapping']]}\npools {r['pool_calls'][0]:,} / "
                         f"{r['pool_calls'][1]:,} calls; true shared {t['cap']}, J = {t['J']:.3f}",
                         fontsize=8, color=INK, loc="left")
        if j == 0:
            ax.set_ylabel(ylab, fontsize=8)
        if i == len(ROWS) - 1:
            ax.set_xlabel("budget B: calls per model", fontsize=8)
h, l = axs[0, 0].get_legend_handles_labels()
h.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.12)); l.append("bands: 10-90% of sub-runs")
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle("Total overlap, Q1: the number of idea types both models can produce (t = inf), from B calls per model.\n"
             "Truth = types seen in both pools. Median of 200 sub-runs; every call is its own list.",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 0.93))
fig.savefig(f"figures/total_overlap{SUF}.png", dpi=150)
print(f"figures/total_overlap{SUF}.png")
