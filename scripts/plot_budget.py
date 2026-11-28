"""Figures from data/pooled/budget_curves.json (run scripts/budget_curves.py first).
  figures/diversity_vs_budget.png   distinct types observed vs budget, per model and granularity
  figures/gap_closed_{tag}.png      observed / Chapman / IPW vs budget, with the full-run count
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("data/pooled/budget_curves.json"))
OUT = Path("figures"); OUT.mkdir(exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SER = {("qwen3-4b", 1): ("#2a78d6", "Qwen3-4B, 1 idea/call"), ("gpt-5.4", 1): ("#eb6834", "GPT-5.4, 1 idea/call"),
       ("gpt-5.4", 5): ("#1baf7a", "GPT-5.4, 5 ideas/call"), ("gpt-5.4", 10): ("#eda100", "GPT-5.4, 10 ideas/call")}
MAPNAME = {"_adj": "judge + audit (coarsest)", "_thr12": "embedding dist < 0.12",
           "_thr08": "embedding dist < 0.08"}
QNAME = {"q1": "Q1", "q2": "Q2"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
TICKS = [100, 200, 400, 800, 1600]


def sel(q, m, model, b):
    return sorted((r for r in R if r["q"] == q and r["mapping"] == m and r["model"] == model and r["b"] == b),
                  key=lambda r: r["B"])


def axis(ax):
    ax.set_xscale("log", base=2); ax.set_xticks(TICKS); ax.set_xticklabels(TICKS)
    ax.minorticks_off(); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


# Figure 1: diversity
panels = [("q1", "_adj"), ("q1", "_thr12"), ("q1", "_thr08"), ("q2", "_thr12"), ("q2", "_thr08")]
fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
for ax, (q, m) in zip(axs.flat, panels):
    ends = []
    for (model, b), (col, lab) in SER.items():
        rs = sel(q, m, model, b)
        if not rs:
            continue
        x = [r["B"] for r in rs]
        ax.fill_between(x, [r["obs_q10"] for r in rs], [r["obs_q90"] for r in rs], color=col, alpha=.15, lw=0)
        ax.plot(x, [r["obs"] for r in rs], color=col, lw=2, marker="o", ms=4, label=lab)
        ends.append(rs[-1]["obs"])
    axis(ax); ax.set_ylim(bottom=0, top=max(ends) * 1.08)
    gap = 0.06 * max(ends); ys = []
    for v in sorted(ends):                       # end labels, nudged apart when they would collide
        ys.append(max(v, ys[-1] + gap) if ys else v)
    for v, y in zip(sorted(ends), ys):
        ax.annotate(f"{v:.0f}", (1600, v), xytext=(1760, y), textcoords="data", va="center", fontsize=8, color=INK)
    ax.set_title(f"{QNAME[q]} — {MAPNAME[m]}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("budget: idea slots (calls x ideas per call)"); ax.set_ylabel("distinct ideas observed")
leg = axs.flat[5]; leg.axis("off")
h, l = axs.flat[0].get_legend_handles_labels()
leg.legend(h, l, loc="center", frameon=False, fontsize=9, title="Generator", title_fontsize=9)
fig.suptitle("Q1 = research ideas, Q2 = why reasoning fails.  Distinct ideas found vs budget (mean of 50 random sub-runs; band = 10th–90th percentile)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(OUT / "diversity_vs_budget.png", dpi=170); plt.close(fig)

# Figure 2: how much of the gap each correction makes up
EST = [("obs", "#8c8b86", "two lists, no correction"), ("chapman", "#eb6834", "Chapman (no weighting)"),
       ("ipw", "#2a78d6", "CRC reweighting (IPW, ours)")]
for m in ("_thr12", "_thr08"):
    cells = [("q1", k) for k in SER] + [("q2", ("qwen3-4b", 1)), ("q2", ("gpt-5.4", 1))]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    for ax, (q, (model, b)) in zip(axs.flat, cells):
        rs = [r for r in sel(q, m, model, b) if r["B"] < 1600]
        x = [r["B"] for r in rs]; ref = rs[0]["N_ref"]
        ax.fill_between(x, [r["obs"] for r in rs], ref, color="#e9e8e4", lw=0, label="missed at this budget")
        ax.axhline(ref, color=INK, lw=1, ls="--")
        ax.annotate(f"seen in full 1600-slot run: {ref}", (x[0], ref), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=INK)
        for k, col, lab in EST:
            ax.plot(x, [r[k] for r in rs], color=col, lw=2, marker="o", ms=4, label=lab)
        for r in rs:
            if r["B"] in (200, 400) and "ipw_gap_closed" in r:
                ax.annotate(f"{100 * r['ipw_gap_closed']:.0f}%", (r["B"], r["ipw"]), xytext=(0, 6),
                            textcoords="offset points", ha="center", fontsize=8, color=INK)
        axis(ax); ax.set_xticks(x); ax.set_xticklabels(x); ax.set_ylim(0, max(ref, max(r["ipw"] for r in rs)) * 1.12)
        ax.set_title(f"{QNAME[q]} — {SER[(model, b)][1]}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("budget: idea slots"); ax.set_ylabel("distinct ideas (count or estimate)")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"How much of the missed part each method makes up — {MAPNAME[m]} (Q1 = research ideas, Q2 = why reasoning fails)\n"
                 "labels: share of the gap (full-run count − observed) closed by IPW, at budgets 200 and 400",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / f"gap_closed{m}.png", dpi=170); plt.close(fig)
print("figures written to", OUT.resolve())
