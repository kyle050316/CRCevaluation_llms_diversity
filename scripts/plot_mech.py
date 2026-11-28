"""Figures for the list-design comparison (data/qwen_mech/diagnose_mech_{q}.json).
  figures/mech_flatness_{q}{sfx}.png  estimate / N_ref vs budget; rows = granularity, cols = design
  figures/mech_chapman.png            Chapman / N_ref and best fixed IPW / N_ref, all designs in one panel
  figures/mech_dependence.png         overlap ratio rho_LP and log-count correlation per design
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/qwen_mech")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--stat", default="median,mean")
a = ap.parse_args()
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"obs": ("#8c8b86", "two lists, no correction"), "chapman": ("#eb6834", "Chapman (no Z)"),
         "fixed_all": ("#2a78d6", "IPW: 3 Z (core-sentence prob., canonical-sentence prob., mode similarity)"),
         "cvsel": ("#e34948", "IPW: model chosen by CV log-loss"),
         "true_pi": ("#6250d6", "IPW: true pi (from the pools)")}
DN = {"iid": "i.i.d. (A, B both default)", "dom": "B = random domain", "per": "B = persona",
      "mod": "B = Qwen2.5-3B", "dom_per": "A = domain, B = persona", "dom_dom": "A, B both random domain",
      "per_per": "A, B both persona", "mod_mod": "A, B both Qwen2.5-3B"}
DCOL = {"iid": "#8c8b86", "dom": "#2a78d6", "per": "#1baf7a", "mod": "#e34948", "dom_per": "#eda100",
        "dom_dom": "#6250d6", "per_per": "#008300", "mod_mod": "#e87ba4"}
QN = {"q1": "Q1 uses of an LLM", "q2": "Q2 why reasoning fails"}
TAGN = {"_thr12": "dist < 0.12", "_thr08": "dist < 0.08"}
TAGS = ["_thr12", "_thr08"]
TOP = 2.0
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
qs = [q for q in a.qs.split(",") if (Path(a.data) / f"diagnose_mech_{q}.json").exists()]
R = {q: json.load(open(Path(a.data) / f"diagnose_mech_{q}.json")) for q in qs}
Path("figures").mkdir(exist_ok=True)


def runs(q, tag, g):
    return sorted((r for r in R[q]["runs"] if r["mapping"] == tag and r["design"] == g), key=lambda r: r["B"])


def dep(q, tag, g):
    x = next(x for x in R[q]["dependence"] if x["mapping"] == tag)
    return x["designs"].get(g)


for q in qs:
    for tag in TAGS:
        designs = [g for g in DN if runs(q, tag, g)]
        nc = 4; nr = int(np.ceil(len(designs) / nc))
        for stat in a.stat.split(","):
            sfx = "_med" if stat == "median" else ""
            fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.5 * nr + 1.4), squeeze=False)
            for ax in axs.flat[len(designs):]:
                ax.axis("off")
            for ax, g in zip(axs.flat, designs):
                rs = runs(q, tag, g)
                ref, x = rs[0]["N_ref"], [r["B"] for r in rs]
                ax.axhline(1, color=INK, lw=1, ls="--")
                for k, (col, lab) in STYLE.items():
                    if k + sfx not in rs[0]:
                        continue
                    y = [r[k + sfx] / ref for r in rs]
                    ax.plot(x, [min(v, TOP) for v in y], color=col, lw=1.8, marker="o", ms=3, label=lab)
                    over = [(xx, v) for xx, v in zip(x, y) if v > TOP]
                    if over:
                        ax.plot([o[0] for o in over], [TOP] * len(over), ls="none", marker="^", ms=6, color=col,
                                clip_on=False)
                dp = dep(q, tag, g)
                rb = " ".join(f"{dp[f'rho_B{b}']:.2f}" for b in (200, 800, 3200) if f"rho_B{b}" in dp)
                ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7); ax.minorticks_off()
                ax.set_ylim(0, TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
                ax.set_title(f"{DN[g]}: truth {ref} types\noverlap ratio, B = 200 / 800 / 3200:\n{rb}",
                             fontsize=8, color=INK, loc="left")
                ax.set_xlabel("budget: total calls (half per list)", fontsize=8)
                ax.set_ylabel("estimate / truth", fontsize=8)
            h, l = axs[0, 0].get_legend_handles_labels()
            h.append(plt.Line2D([], [], ls="none", marker="^", ms=6, color=INK2)); l.append("value above 2 (off the chart)")
            fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
            fig.suptitle(f"{QN[q]}, {TAGN[tag]}: estimate / truth by list design ({stat} of 50 sub-runs)\n"
                         "Sub-runs: independent calls drawn with replacement from each list's own pool. "
                         "Truth: types either pool can produce.\nOverlap ratio = N sum piA piB / (sum piA sum piB), "
                         "piX = inclusion probability in list X at that budget: 1 = independent lists, "
                         "> 1 Chapman too low, < 1 Chapman too high.", x=0.01, ha="left", fontsize=9.5, color=INK)
            fig.tight_layout(rect=(0, 0.07, 1, 0.97))
            fig.savefig(f"figures/mech_flatness_{q}{tag}{sfx}.png", dpi=160); plt.close(fig)

# all designs in one panel: Chapman and IPW (all Z)
FH = 3.9 * len(qs) + 0.8
fig, axs = plt.subplots(len(qs), 2 * len(TAGS), figsize=(16, FH), squeeze=False)
for i, q in enumerate(qs):
    for j, tag in enumerate(TAGS):
        for c, (k, kl) in enumerate((("chapman", "Chapman (no Z)"), ("fixed_all", "IPW, all three Z"))):
            ax = axs[i, 2 * j + c]
            ax.axhline(1, color=INK, lw=1, ls="--")
            for g in DN:
                rs = runs(q, tag, g)
                if not rs:
                    continue
                x = [r["B"] for r in rs]
                ax.plot(x, [min(r[k + "_med"] / r["N_ref"], TOP) for r in rs], color=DCOL[g], lw=2, marker="o",
                        ms=3.5, label=DN[g], ls="-" if g in ("iid", "dom", "per", "mod", "dom_per") else (0, (3, 1.5)))
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7.5); ax.minorticks_off()
            ax.set_ylim(0, TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.set_title(f"{QN[q]}, {TAGN[tag]}: {kl}", fontsize=9, color=INK, loc="left")
            ax.set_xlabel("budget: total calls"); ax.set_ylabel("median estimate / truth")
fig.suptitle("Chapman and IPW by list design: median of 50 sub-runs / that design's truth "
             "(types either of its pools can produce)", x=0.01, ha="left", fontsize=10.5, color=INK)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.75 / FH, 1, 1 - 0.35 / FH)); fig.savefig("figures/mech_chapman.png", dpi=160); plt.close(fig)

# overlap ratio vs budget, per design
BR = (100, 200, 400, 800, 1600, 3200)
fig, axs = plt.subplots(1, len(qs) * len(TAGS), figsize=(max(4.4 * len(qs) * len(TAGS), 10), 4.8), squeeze=False)
for ax, (q, t) in zip(axs[0], [(q, t) for q in qs for t in TAGS]):
    for g in DN:
        dp = dep(q, t, g)
        if not dp or "rho_B100" not in dp:
            continue
        ax.plot(BR, [dp[f"rho_B{b}"] for b in BR], color=DCOL[g], lw=2, marker="o", ms=3.5,
                ls="-" if g in ("iid", "dom", "per", "mod", "dom_per") else (0, (3, 1.5)), label=DN[g])
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(BR); ax.set_xticklabels(BR, fontsize=7.5)
    ax.minorticks_off(); ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels([0.1, 0.25, 0.5, 1, 2, 4, 8])
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{QN[q]}, {TAGN[t]}", fontsize=9.5, color=INK, loc="left")
    ax.set_xlabel("budget: total calls (half per list)"); ax.set_ylabel("overlap ratio (1 = independent)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.suptitle("Dependence between the two lists at each budget: overlap ratio N sum piA piB / (sum piA sum piB) "
             "from the pools.\nChapman is roughly truth / ratio. Dashed: both lists from one non-default pool.",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.13, 1, 0.9)); fig.savefig("figures/mech_dependence.png", dpi=160)
print("figures written")
