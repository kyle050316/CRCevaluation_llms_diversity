"""GPT-6.2-sol two-list designs (data/gpt_mech/analysis{tag}.json) -> figures/gpt_mech.png.
Rows: dist < 0.12 / 0.08; columns: design. Curves: estimate / truth (median of 200 sub-runs) vs calls per list."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("data/gpt_mech")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"obs": ("#8c8b86", "two lists, no correction"), "chapman": ("#eb6834", "Chapman (no Z)"),
         "ipw_position": ("#2a78d6", "IPW, Z = mean list position"), "true_pi": ("#6250d6", "IPW, true pi (from the pool)")}
DN = {"iid": "i.i.d. (A, B both default)", "dom": "A = default, B = random domain",
      "dom_dom": "A, B both random domain"}
TAGN = {"_thr12": "dist < 0.12", "_thr08": "dist < 0.08"}
TOP = 2.0
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, axs = plt.subplots(2, 3, figsize=(12, 8.2), squeeze=False)
for i, tag in enumerate(TAGN):
    R = json.load(open(D / f"analysis{tag}.json"))
    for j, g in enumerate(DN):
        ax = axs[i, j]
        rs = sorted((r for r in R if r["design"] == g), key=lambda r: r["n_calls_per_list"])
        x = [r["n_calls_per_list"] for r in rs]
        ax.axhline(1, color=INK, lw=1, ls="--")
        for k, (col, lab) in STYLE.items():
            y = [r[k] for r in rs]
            ax.plot(x, [min(v, TOP) for v in y], color=col, lw=1.8, marker="o", ms=3, label=lab)
            over = [(xx, v) for xx, v in zip(x, y) if v > TOP]
            if over:
                ax.plot([o[0] for o in over], [TOP] * len(over), ls="none", marker="^", ms=6, color=col, clip_on=False)
        rb = " ".join(f"{r['rho_budget']:.2f}" for r in rs)
        ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x); ax.minorticks_off()
        ax.set_ylim(0, TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{DN[g]}, {TAGN[tag]}: truth {rs[0]['N_union']} types\noverlap ratio by budget: {rb}",
                     fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("calls per list (20 ideas each)", fontsize=8.5); ax.set_ylabel("median estimate / truth", fontsize=8.5)
h, l = axs[0, 0].get_legend_handles_labels()
h.append(plt.Line2D([], [], ls="none", marker="^", ms=6, color=INK2)); l.append("value above 2 (off the chart)")
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle("GPT-6.2-sol, Q1 (200 default calls + 200 random-domain calls, 20 ideas per call, $2.55)\n"
             "Sub-runs: calls drawn with replacement from each list's 200-call pool (200 per point). "
             "Truth: types either pool contains.\nCaution: 78-89% of the domain pool's types appear in a single call, "
             "so this world cannot show the rare tail; dependence is understated.",
             x=0.01, ha="left", fontsize=9.5, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.955))
fig.savefig("figures/gpt_mech.png", dpi=160)
print("figures/gpt_mech.png")
