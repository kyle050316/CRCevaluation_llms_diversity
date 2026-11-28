"""Estimate / reference vs budget, from diagnose_pi_{q}.json. The flat line at 1 is what an unbiased
estimator of the full-run count would give; the true-pi estimator is unbiased for it by construction.
Usage: plot_diag.py [--data data/pooled] [--tag _thr12] [--out figures/flatness_thr12.png] [--ref_label ...]
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--tag", default="_thr12")
ap.add_argument("--models", default="qwen3-4b,gpt-5.4")
ap.add_argument("--methods", default="obs,chapman,z4,z4lp,true_pi")
ap.add_argument("--ref_label", default="full 1600-call run")
ap.add_argument("--out", default=None)
a = ap.parse_args()
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"obs": ("#8c8b86", "two lists, no correction"), "chapman": ("#eb6834", "Chapman (no Z)"),
         "z4": ("#2a78d6", "IPW, Z = 4 content scores"), "z4lp": ("#1baf7a", "IPW, Z = 4 scores + Qwen log-prob"),
         "lp_title": ("#e87ba4", "IPW, Z = 4 scores + title log-prob"),
         "z_all": ("#eda100", "IPW, Z = all features"),
         "true_pi": ("#6250d6", "IPW, true pi (from reference counts)")}
NAME = {"qwen3-4b": "Qwen3-4B", "gpt-5.4": "GPT-5.4"}
QN = {"q1": "Q1 research ideas", "q2": "Q2 why reasoning fails"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
models = a.models.split(",")
meths = a.methods.split(",")
TOP = 2.2
fig, axs = plt.subplots(2, len(models), figsize=(5.2 * len(models), 7.2), squeeze=False)
for i, q in enumerate(("q1", "q2")):
    f = Path(a.data) / f"diagnose_pi_{q}.json"
    R = [r for r in json.load(open(f)) if r["mapping"] == a.tag]
    for j, m in enumerate(models):
        ax = axs[i, j]
        rs = sorted((r for r in R if r["model"] == m), key=lambda r: r["B"])
        if not rs:
            ax.axis("off"); continue
        ref = rs[0]["N_ref"]; x = [r["B"] for r in rs]
        ax.axhline(1, color=INK, lw=1, ls="--")
        for k in meths:
            if k not in rs[0] or (k == "z4lp" and m != "qwen3-4b"):
                continue
            col, lab = STYLE[k]
            y = [r[k] / ref for r in rs]
            if k + "_q10" in rs[0] and k in ("true_pi", "z4lp"):
                ax.fill_between(x, [min(r[k + "_q10"] / ref, TOP) for r in rs],
                                [min(r[k + "_q90"] / ref, TOP) for r in rs], color=col, alpha=.13, lw=0)
            yc = [min(v, TOP) for v in y]
            ax.plot(x, yc, color=col, lw=2, marker="o", ms=4, label=lab)
            for xx, v in zip(x, y):
                if v > TOP:
                    ax.annotate(f"{v:.1f}x", (xx, TOP), xytext=(0, -11), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK)
        ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x); ax.minorticks_off()
        ax.set_ylim(0, TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{QN[q]} — {NAME[m]}  (reference = {ref} types)", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("budget: calls (1 idea each)"); ax.set_ylabel("estimate / reference count")
h, l = [], []
for ax in axs.flat:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.suptitle(f"Estimate divided by the {a.ref_label} count ({a.tag.strip('_')}); 1 = matches the reference.\n"
             "Mean of 50 random sub-runs; bands = 10th-90th percentile; values above 2.2 are marked.",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = a.out or f"figures/flatness{a.tag}.png"
fig.savefig(out, dpi=170); print("wrote", out)
