"""Figures for the two-model overlap check (data/overlap_check_{gpt,qwen,claude}.json from diagnose_overlap.py).
  figures/overlap_cap.png  theta^cap_t estimate / truth vs budget, rows = pair x granularity, columns = t
  figures/overlap_J.png    J_t (Jaccard at a common budget of tB calls per model) against t, truth vs estimates
Usage: plot_overlap.py            the GPT and Qwen pairs (figures above)
       plot_overlap.py claude     gpt-6.2-sol vs claude-opus-5-5: figures/overlap_{cap,J}_claude.png
"""
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
# colour = method, fixed categorical order; line style is a second cue
METHODS = [("sdrk10", "#2a78d6", "-", "S-DRK, 10 lists, inclusion-exclusion", True),
           ("sdrk10d", "#eda100", "--", "S-DRK, 10 lists, direct (shared types only)", True),
           ("knowsum", "#1baf7a", "-", "KnowSum, inclusion-exclusion", True),
           ("sdrk2", "#eb6834", "-", "S-DRK, 2 lists, inclusion-exclusion", False),
           ("obs", "#8c8b86", ":", "observed overlap at budget B (no extrapolation)", False)]
LO, HI = -0.5, 2.5
TN = {"_thr08": "dist < 0.08", "_thr12": "dist < 0.12", "_thr20": "dist < 0.20", "_thr25": "dist < 0.25"}
SHOW = (("gpt", "_thr12"), ("gpt", "_thr20"), ("qwen", "_thr12"), ("qwen", "_thr20"))   # rows of both figures
SHOW_CLAUDE = (("claude", "_thr12"), ("claude", "_thr20"), ("claude", "_thr25"))
SUF = "_claude" if sys.argv[1:] == ["claude"] else ""


def rows(show):
    got = {w: {r["mapping"]: r for r in json.load(open(f"data/overlap_check_{w}.json"))} for w in {w for w, _ in show}}
    return [got[w][m] for w, m in show if m in got[w]]


def cap_figure(res):
    TS = ("2", "4", "11", "inf")
    fig, axs = plt.subplots(len(res), len(TS), figsize=(14, 3.0 * len(res) + 1.2), squeeze=False)
    for i, r in enumerate(res):
        x = [b["B"] for b in r["budgets"]]
        for j, t in enumerate(TS):
            ax = axs[i, j]
            ax.axhline(1, color=INK, lw=1, ls="--")
            ax.axhline(0, color=GRID, lw=0.8)
            for m, col, ls, lab, band in METHODS:
                key = f"{m}|{t}" if not (m == "sdrk10" and t == "inf") else "sdrkB|inf"
                if key not in r["budgets"][0]["est"]:
                    continue
                e = [b["est"][key]["cap"] for b in r["budgets"]]
                if band:
                    ax.fill_between(x, [np.clip(v["ratio_q10"], LO, HI) for v in e],
                                    [np.clip(v["ratio_q90"], LO, HI) for v in e], color=col, alpha=0.10, lw=0)
                ax.plot(x, [np.clip(v["ratio_med"], LO, HI) for v in e], color=col, ls=ls, lw=1.8, marker="o",
                        ms=3, label=lab)
            ax.set_ylim(LO, HI)
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7.5); ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            tr = [b["truth"][t]["cap"] for b in r["budgets"]]
            tl = f"t = {t}"
            ax.set_title(f"{r['pair'].split(', Q1')[0]}, {TN[r['mapping']]}, {tl}\n"
                         f"true shared types: {tr[0]:,.0f} (B = {x[0]}) to {tr[-1]:,.0f} (B = {x[-1]})",
                         fontsize=8, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("shared ideas: estimate / truth", fontsize=8)
            if i == len(res) - 1:
                ax.set_xlabel("budget B: calls per model", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.12)); l.append("bands: 10-90% of sub-runs")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Two-model overlap, Q1: expected number of ideas both models produce when each makes tB calls "
                 "(theta^cap_t), from B calls per model.\nMedian of 200 sub-runs / truth, clipped to "
                 f"[{LO}, {HI}]. At t = inf, inclusion-exclusion uses each set's Chao lower bound.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(f"figures/overlap_cap{SUF}.png", dpi=150)
    print(f"figures/overlap_cap{SUF}.png")


def j_figure(res, pick):
    TS = ("1", "2", "4", "11", "inf")
    xs = [1, 2, 4, 11, 30]
    fig, axs = plt.subplots(1, len(res), figsize=(3.6 * len(res), 3.8), squeeze=False)
    for j, r in enumerate(res):
        ax = axs[0, j]
        b = next(b for b in r["budgets"] if b["B"] == pick[r["pair"].split(",")[0]])
        ax.plot(xs, [b["truth"][t]["J"] for t in TS], color=INK, lw=2.2, marker="o", ms=4, label="truth")
        for m, col, ls, lab, _ in METHODS:
            pts = [(x, b["est"][f"{m}|{t}"]["J"]["med"]) for x, t in zip(xs, TS) if f"{m}|{t}" in b["est"]]
            if m == "sdrk10" and "sdrkB|inf" in b["est"]:
                pts = [p for p in pts if p[0] != 30] + [(30, b["est"]["sdrkB|inf"]["J"]["med"])]
            if pts:
                ax.plot(*zip(*pts), color=col, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
        ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["1", "2", "4", "11", "inf"]); ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{r['pair'].split(', Q1')[0]}\n{TN[r['mapping']]}, B = {b['B']} calls per model",
                     fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("t (each model makes tB calls)", fontsize=8)
        if j == 0:
            ax.set_ylabel("Jaccard J_t (median over sub-runs)", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Jaccard overlap at a common budget, J_t = theta^cap_t / theta^cup_t: truth and the median of 200 sub-runs per method.\n"
                 "Its dependence on t varies with the pair and the type mapping (t = inf: the pool-level sets)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 0.88))
    fig.savefig(f"figures/overlap_J{SUF}.png", dpi=150)
    print(f"figures/overlap_J{SUF}.png")


if __name__ == "__main__":
    res = rows(SHOW_CLAUDE if SUF else SHOW)
    cap_figure(res)
    j_figure(res, {"gpt-6.2-sol vs gpt-5.4": 40, "Qwen3-4B vs Qwen2.5-3B": 400, "gpt-6.2-sol vs claude-opus-5.5": 40})
