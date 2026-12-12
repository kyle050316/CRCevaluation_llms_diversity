"""Figure for the three-list run: relative error of TP (= precision) per builder, estimator and list setting.

usage: ~/Downloads/crc_codex_exp1/.venv/bin/python -I scripts/plot_three.py three_main
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 9.5,
                     "figure.facecolor": "#fcfcfb", "savefig.dpi": 200})
INK = "#0b0b0b"
EST = [("union", "Union scoring"), ("ipw2_AB", "Two-list IPW (A, B)"),
       ("ipw3_2a_AC|B", "Three-list IPW, assumption 2a (A–C | B missed)"), ("ipw3h_2a_AC|B", "  same, model-specific"),
       ("ipw3_2a_AB|C", "Three-list IPW, assumption 2a (A–B | C missed)"), ("ipw3h_2a_AB|C", "  same, model-specific"),
       ("ipw3_2b", "Three-list IPW, assumption 2b (no three-way interaction)"), ("ipw3h_2b", "  same, model-specific")]
BLD = [("Q14", "Qwen-14B"), ("Q14W", "Qwen-14B\nall uses"), ("L8M", "Llama-8B"),
       ("KR5", "RotatE\ntop 5"), ("KR10", "RotatE\ntop 10"), ("KR25", "RotatE\ntop 25")]
LNAME = {"BXold": "PubTator≤2004", "BXh2": "PubTator random 1/4", "BXh1": "PubTator random 1/8", "LR": "Llama reads",
         "MR": "Mistral reads", "QM": "Qwen memory"}


def main(tag):
    df = pd.read_csv(ROOT / f"results/{tag}_summary.csv")
    settings = list(dict.fromkeys(zip(df.A, df.B, df.C)))
    ncol = 3; nrow = int(np.ceil(len(settings) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15.5, 4.3 * nrow), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])
    for ax, (a, b, c) in zip(np.atleast_1d(axes).ravel(), settings):
        sub = df[(df.A == a) & (df.B == b) & (df.C == c)]
        M = np.array([[sub[(sub.estimator == e) & (sub.builder == bn)].rel_err.iloc[0] * 100 for bn, _ in BLD]
                      for e, _ in EST])
        cov = np.array([[sub[(sub.estimator == e) & (sub.builder == bn)].covers.iloc[0] for bn, _ in BLD] for e, _ in EST])
        ax.imshow(np.clip(M, -40, 40), cmap=cmap, vmin=-40, vmax=40, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.0f}" + ("✓" if cov[i, j] else ""), ha="center", va="center", fontsize=8,
                        color="#fcfcfb" if abs(M[i, j]) > 28 else INK)
        ax.set_xticks(range(len(BLD))); ax.set_xticklabels([l for _, l in BLD], fontsize=7.5)
        ax.set_yticks(range(len(EST))); ax.set_yticklabels([l for _, l in EST])
        ax.set_title(f"A = {LNAME.get(a, a)}\nB = {LNAME.get(b, b)}, C = {LNAME.get(c, c)}", fontsize=9.5, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Three-list estimates: relative error (%) of the number of correct edges, i.e. precision (blue = under, red = over, ✓ = 95% interval covers the truth)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / f"results/figs/fig5_{tag}.png"
    fig.savefig(out)
    print(out)




def fig_compare(tag):
    """two lists vs three lists: N error, LLM-builder MAE and RotatE relative error per list setting"""
    c = pd.read_csv(ROOT / f"results/{tag}_compare.csv")
    sets = list(dict.fromkeys(c.setting))
    short = {s: s.replace("BXold", "≤2004").replace("BXh2", "random 1/4").replace("BXh1", "random 1/8").replace("+LR+", " + ")
             for s in sets}
    ests = [("union", "Union scoring", "#8a8983"), ("ipw2_AB", "Two-list IPW", "#2a78d6"),
            ("ipw3h_2a_AC|B", "Three-list 2a (A–C | B missed), model-specific", "#eb6834"),
            ("ll2bh", "Three-list log-linear 2b, model-specific", "#1baf7a"),
            ("ipw3h_2b", "Three-list multinomial 2b, model-specific", "#6250d6")]
    panels = [("N_err%", "Relative error of the number of true edges N (%)"), ("LLM_MAE_pp", "Evaluated LLMs: precision error (points)"),
              ("KGE_relerr%", "RotatE: relative precision error (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(sets))
    for ax, (col, title) in zip(axes, panels):
        for k, (e, lab, colr) in enumerate(ests):
            v = [c[(c.setting == s) & (c.estimator == e)][col].iloc[0] for s in sets]
            ax.plot(x + (k - 2) * 0.12, v, "o", ms=6.5, color=colr, mec="#fcfcfb", mew=1.2, label=lab)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(x); ax.set_xticklabels([short[s] for s in sets], fontsize=8.5, rotation=20)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_xlabel("list A + list C (B is always Llama reading abstracts)", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Two lists vs three lists (ideal lists; 0 = exact)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    out = ROOT / f"results/figs/fig6_{tag}_compare.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    t = sys.argv[1] if len(sys.argv) > 1 else "three_main"
    main(t)
    if (ROOT / f"results/{t}_compare.csv").exists():
        fig_compare(t)


def fig_forest(new_tag="lit_main", old_tag="three_ll", setting=("BXh2", "LR", "QM")):
    """per builder: relative error of precision with 95% interval, old Z vs new Z, two vs three lists"""
    new = pd.read_csv(ROOT / f"results/{new_tag}_summary.csv"); old = pd.read_csv(ROOT / f"results/{old_tag}_summary.csv")
    a, b, c = setting
    pick = lambda df: df[(df.A == a) & (df.B == b) & (df.C == c)]
    new, old = pick(new), pick(old)
    rows = [(old, "union", "Union scoring", "#8a8983"), (old, "ipw2_AB", "Two-list IPW, original Z", "#86b6ef"),
            (new, "ipw2_AB", "Two-list IPW, new Z (adds the other half of the literature)", "#2a78d6"),
            (new, "ll2bh", "Three-list log-linear 2b, new Z, model-specific", "#eb6834")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    for ax, group, title in [(axes[0], ["Q14", "Q14W", "L8M"], "Evaluated LLMs"),
                             (axes[1], ["KR5", "KR10", "KR25"], "Evaluated RotatE (KGE) models")]:
        for i, bn in enumerate(group):
            y0 = (len(group) - 1 - i) * 5
            for j, (df, e, lab, colr) in enumerate(rows):
                r = df[(df.builder == bn) & (df.estimator == e)].iloc[0]
                y = y0 + 1.5 - j
                lo, hi = (r.ci_lo / r.truth - 1) * 100, (r.ci_hi / r.truth - 1) * 100
                ax.plot([lo, hi], [y, y], color=colr, lw=2, solid_capstyle="round")
                ax.plot(r.rel_err * 100, y, "o", ms=6.5, color=colr, mec="#fcfcfb", mew=1.3, label=lab if i == 0 else None)
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_yticks([(len(group) - 1 - i) * 5 for i in range(len(group))])
        tr = {bn: new[(new.builder == bn)].truth.iloc[0] * 100 for bn in group}
        nm = {"Q14": "Qwen-14B from memory", "Q14W": "Qwen-14B all uses", "L8M": "Llama-8B from memory",
              "KR5": "RotatE top 5", "KR10": "RotatE top 10", "KR25": "RotatE top 25"}
        ax.set_yticklabels([f"{nm[bn]}\ntruth {tr[bn]:.1f}%" for bn in group])
        ax.set_xlabel("relative error of precision (%); bars = 95% interval")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Before and after: A = PubTator on a random 1/4 of papers, B = Llama reading abstracts, C = Qwen from memory\n(ideal lists; 200 drug-level bootstrap replicates)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    out = ROOT / "results/figs/fig7_new_z_forest.png"
    fig.savefig(out)
    print(out)
