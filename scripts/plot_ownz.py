"""Mechanism-matched Z (data/qwen_mech/diagnose_ownz_{q}.json) -> figures/ownz.png.
Rows: granularity; columns: (question, design) for the same-pool designs. Median of 50 sub-runs / truth,
shaded band = 10-90% of sub-runs for the own-prompt Z."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("data/qwen_mech")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"chapman": ("#eb6834", "Chapman (no Z)"),
         "fixed_lp_canon": ("#8c8b86", "IPW, Z = canonical-sentence prob. under the default prompt"),
         "fixed_lp_own": ("#2a78d6", "IPW, Z = canonical-sentence prob. under the item's own prompt"),
         "fixed_lp_dommarg": ("#1baf7a", "IPW, Z = mean over the 30 domains of that prob. (Q1 domain only)"),
         "true_pi": ("#6250d6", "IPW, true pi (from the pool)")}
DN = {"dom_dom": "A, B both random domain", "per_per": "A, B both persona"}
QN = {"q1": "Q1", "q2": "Q2"}
TAGN = {"_thr12": "dist < 0.12", "_thr08": "dist < 0.08"}
TOP = 2.0
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
R = {q: json.load(open(D / f"diagnose_ownz_{q}.json")) for q in QN if (D / f"diagnose_ownz_{q}.json").exists()}
cols = [(q, g) for q in R for g in DN]
fig, axs = plt.subplots(2, len(cols), figsize=(3.3 * len(cols), 7.6), squeeze=False)
for i, tag in enumerate(TAGN):
    for j, (q, g) in enumerate(cols):
        ax = axs[i, j]
        rs = sorted((r for r in R[q]["runs"] if r["mapping"] == tag and r["design"] == g), key=lambda r: r["B"])
        x, ref = [r["B"] for r in rs], rs[0]["N_ref"]
        ax.axhline(1, color=INK, lw=1, ls="--")
        ax.fill_between(x, [r["fixed_lp_own_q10"] / ref for r in rs], [min(r["fixed_lp_own_q90"] / ref, TOP) for r in rs],
                        color="#2a78d6", alpha=0.12, lw=0)
        for k, (col, lab) in STYLE.items():
            if k + "_med" not in rs[0] or (k == "fixed_lp_dommarg" and g != "dom_dom"):
                continue                           # the 30-domain mean is defined for domain items only
            ax.plot(x, [min(r[k + "_med"] / ref, TOP) for r in rs], color=col, lw=1.8, marker="o", ms=3, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7); ax.minorticks_off()
        ax.set_ylim(0, 1.6 if TOP > 1.6 else TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{QN[q]}, {DN[g]}, {TAGN[tag]}\ntruth {ref} types", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("budget: total calls", fontsize=8); ax.set_ylabel("median estimate / truth", fontsize=8)
hl = {}
for ax in axs.flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        hl.setdefault(l, h)
hl["band: 10-90% of sub-runs, own-prompt Z"] = plt.Rectangle((0, 0), 1, 1, color="#2a78d6", alpha=0.12)
fig.legend(list(hl.values()), list(hl.keys()), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.suptitle("Mechanism-matched Z: both lists from one pool (Qwen3-4B), median of 50 sub-runs / truth.\n"
             "Z uses only the items' text and each call's recorded domain or persona, no counts.",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.12, 1, 0.955))
fig.savefig("figures/ownz.png", dpi=160)
print("figures/ownz.png")
