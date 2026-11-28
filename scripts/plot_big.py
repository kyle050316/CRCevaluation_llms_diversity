"""Figures for the large Qwen pool (data/qwen_big/diagnose_pi_{q}.json).
  figures/big_flatness_{name}.png   estimate / N_ref vs budget; rows = question, cols = granularity
  figures/big_zinfo.png             R^2 of log(type frequency) on each Z set
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/qwen_big")
ap.add_argument("--stat", default="mean,median")
ap.add_argument("--sets", default="main:obs,chapman,fixed_lp_lme,fixed_mode_sim,fixed_all,cvsel,true_pi")
a = ap.parse_args()
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLE = {"obs": ("#8c8b86", "two lists, no correction"), "chapman": ("#eb6834", "Chapman (no Z)"),
         "fixed_z4": ("#2a78d6", "IPW: 4 content scores"), "fixed_lp_full": ("#1baf7a", "IPW: full-text log-prob"),
         "fixed_lp_title": ("#e87ba4", "IPW: core-sentence log-prob"),
         "fixed_lp_lme": ("#1baf7a", "IPW: core-sentence mean probability"),
         "fixed_emb_pc": ("#008300", "IPW: embedding PCs"), "fixed_verbal": ("#eda100", "IPW: verbalized probability"),
         "fixed_mcpref": ("#e34948", "IPW: multiple-choice preference"),
         "fixed_mode_sim": ("#eda100", "IPW: similarity to mode answers"),
         "fixed_all": ("#2a78d6", "IPW: core-sentence prob. + mode similarity"),
         "cvsel": ("#e34948", "IPW: model chosen by CV log-loss"),
         "split_cnt": ("#1baf7a", "IPW: repetition count from a held-back third (split)"),
         "split_cnt_strat": ("#008300", "Chapman within count bins (split)"),
         "split_cnt_lme": ("#eda100", "IPW: count + core-sentence prob. (split)"),
         "true_pi": ("#6250d6", "IPW: true pi (from the 8,000-call pool)")}
QN = {"q1": "Q1 uses of an LLM", "q2": "Q2 why reasoning fails"}
TAGN = {"_thr12": "dist < 0.12", "_thr08": "dist < 0.08"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
R = {q: json.load(open(Path(a.data) / f"diagnose_pi_{q}.json")) for q in ("q1", "q2")}
tags = ["_thr12", "_thr08"]
TOP = 2.2
Path("figures").mkdir(exist_ok=True)
for stat, spec in [(st_, sp_) for st_ in a.stat.split(",") for sp_ in a.sets.split(";")]:
    sfx = "" if stat == "mean" else "_med"
    name, meths = spec.split(":"); meths = meths.split(",")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    for i, q in enumerate(("q1", "q2")):
        for j, tag in enumerate(tags):
            ax = axs[i, j]
            rs = sorted((r for r in R[q] if r["mapping"] == tag), key=lambda r: r["B"])
            ref = rs[0]["N_ref"]; x = [r["B"] for r in rs]
            ax.axhline(1, color=INK, lw=1, ls="--")
            for k in meths:
                if k not in rs[0]:
                    continue
                col, lab = STYLE[k]
                y = [r[k + sfx] / ref for r in rs]
                if k == "true_pi":
                    ax.fill_between(x, [r[k + "_q10"] / ref for r in rs], [min(r[k + "_q90"] / ref, TOP) for r in rs],
                                    color=col, alpha=.13, lw=0)
                ax.plot(x, [min(v, TOP) for v in y], color=col, lw=2, marker="o", ms=4, label=lab)
                for xx, v in zip(x, y):
                    if v > TOP:
                        ax.annotate(f"{v:.1f}x", (xx, TOP), xytext=(0, -11), textcoords="offset points",
                                    ha="center", fontsize=7.5, color=INK)
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x); ax.minorticks_off()
            ax.set_ylim(0, TOP); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.set_title(f"{QN[q]}, {TAGN[tag]}: reference {ref} types ({rs[0]['M']:,} calls)",
                         fontsize=9, color=INK, loc="left")
            ax.set_xlabel("budget: total calls, split equally into the two lists"); ax.set_ylabel("estimate / reference count")
    h, l = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Qwen3-4B, 8,000-call pool; sub-runs = independent calls drawn with replacement from it. "
                 f"Estimate / reference count vs budget\n({stat} of 50 sub-runs; violet band = 10th-90th percentile "
                 "of the true-pi estimate). Fixed lines: same softmax fit (C = 1), only Z changes.",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"figures/big_flatness_{name}{sfx}.png", dpi=170); plt.close(fig)

# Z information
order = ["z4", "verbal", "mcpref", "emb_pc", "mode_sim", "lp_full", "lp_title", "lp_lme", "all"]
lab = {"z4": "4 scores", "verbal": "verbalized\nprobability", "mcpref": "multiple-choice\npreference",
       "emb_pc": "embedding\nPCs", "mode_sim": "similarity to\nmode answers", "lp_full": "full-text\nlog-prob",
       "lp_title": "core-sentence\nlog-prob", "lp_lme": "core-sentence\nmean prob.", "all": "all"}
panels = [(q, t) for q in ("q1", "q2") for t in tags]
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
fig, ax = plt.subplots(figsize=(11, 4.2))
keys = [k for k in order if k in R["q1"][0]["info"]["R2"]]
w = 0.8 / len(panels)
for p, (q, t) in enumerate(panels):
    info = next(r for r in R[q] if r["mapping"] == t)["info"]["R2"]
    xs = np.arange(len(keys)) + (p - (len(panels) - 1) / 2) * w
    ax.bar(xs, [max(info[k], 0) for k in keys], w * 0.92, color=cols[p], label=f"{QN[q]}, embedding {TAGN[t]}")
ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([lab[k] for k in keys])
ax.set_ylabel("cross-validated R² of log(frequency) on Z"); ax.set_ylim(0, 1)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
ax.set_title("How much of the variation in idea frequency each Z explains (8,000-call pool, all types)",
             fontsize=10.5, color=INK, loc="left")
fig.tight_layout(); fig.savefig("figures/big_zinfo.png", dpi=170)
print("figures written")
