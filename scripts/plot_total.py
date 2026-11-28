"""Growth of the total-N lower bound with the number of calls (data/estimate_total.json) -> figures/total_N_growth.png.
Panels: Qwen-family pools on Q1 and Q2, GPT-6.2-sol pools on Q1 (dist < 0.08). Per pool: solid = S-DRK J = 2
lower bound with every call its own list; dashed = distinct types observed. Nested random subsamples of the pool."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # reference categorical slots 1-4, fixed order
NAME = {"default": "Qwen3-4B, default", "dom": "Qwen3-4B, random domain", "per": "Qwen3-4B, persona",
        "mod": "Qwen2.5-3B, default", "G1": "GPT-6.2-sol, default", "H1": "GPT-6.2-sol, random domain"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
R = [r for r in json.load(open("data/estimate_total.json")) if r["mapping"] == "_thr08"]
panels = [("Qwen family, Q1 (1 idea per call)", [r for r in R if r["q"] == "q1" and r["pool"] in NAME and
                                                 not r["pool"].startswith(("G", "H"))]),
          ("Qwen family, Q2 (1 idea per call)", [r for r in R if r["q"] == "q2"]),
          ("GPT-6.2-sol, Q1 (20 ideas per call)", [r for r in R if r["pool"] in ("G1", "H1")])]
fig, axs = plt.subplots(1, 3, figsize=(13, 5.2))
for ax, (title, rs) in zip(axs, panels):
    for i, r in enumerate(rs):
        col = SERIES[i]
        x = sorted(int(k) for k in r["growth"])
        lb = [r["growth"][str(k)]["J2"] for k in x]
        ob = [r["growth"][str(k)]["n"] for k in x]
        ax.plot(x, ob, color=col, lw=1.2, ls="--", marker="o", ms=3)
        ax.plot(x, lb, color=col, lw=2, marker="o", ms=4, label=NAME[r["pool"]])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    xs = sorted({int(k) for r in rs for k in r["growth"]})
    # direct labels in a column right of the data, spread apart in log space, with a thin leader line
    ends = sorted((r["growth"][str(max(int(k) for k in r["growth"]))]["J2"], r) for r in rs)
    ys, gap = [], 0.15
    for y, _ in ends:
        ly = np.log10(y)
        ys.append(max(ly, ys[-1] + gap) if ys else ly)
    for (y, r), ly in zip(ends, ys):
        xe = max(int(k) for k in r["growth"])
        ax.annotate(f"{NAME[r['pool']]}\n≥ {y:,.0f} (seen {r['growth'][str(xe)]['n']:,})", (xe, y),
                    xytext=(xs[-1] * 1.35, 10 ** ly), textcoords="data", fontsize=7.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=3))
    ax.set_xticks(xs); ax.set_xticklabels([f"{v:,}" for v in xs], fontsize=7.5); ax.minorticks_off()
    ax.set_xlim(xs[0] / 1.3, xs[-1] * 6.5)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("calls used (nested random subsamples of the pool)", fontsize=8)
axs[0].set_ylabel("idea types (log scale)", fontsize=8)
h = [plt.Line2D([], [], color=INK2, lw=2, marker="o", ms=4),
     plt.Line2D([], [], color=INK2, lw=1.2, ls="--", marker="o", ms=3)]
fig.legend(h, ["lower bound on N (S-DRK J = 2, every call its own list; = Chao)", "distinct types observed"],
           loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.suptitle("Total number of idea types N, dist < 0.08: the lower bound is still rising at the full pool, "
             "so N itself is not reached", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig("figures/total_N_growth.png", dpi=160)
print("figures/total_N_growth.png")
