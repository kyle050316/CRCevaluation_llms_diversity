"""Figures for the multiple-list check (data/qwen_mech/diagnose_multilist_{q}.json).
  figures/multilist_N{tag}.png  N_hat / N_ref vs budget; rows = question, columns = pool
  figures/multilist_D{tag}.png  D_hat(tB) / D(tB) vs budget for t = 2, 4
Median of 50 sub-runs (25 at B = 3200); shaded band = 10-90% of sub-runs for the curve named in the legend."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("data/qwen_mech")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PN = {"default": "default prompt", "dom": "random domain", "per": "persona"}
QN = {"q1": "Q1", "q2": "Q2"}
TAGN = {"_thr12": "dist < 0.12", "_thr08": "dist < 0.08"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
R = {q: json.load(open(D / f"diagnose_multilist_{q}.json")) for q in QN}


def key(k, K, B):
    return f"{k}|{B if K == 'B' else K}"


N_CURVES = [("chapman", None, "#eb6834", "Chapman (2 lists)", "-"),
            ("J2", 10, "#8c8b86", "S-DRK J=2, 10 lists, no X (= Chao, lower bound)", "-"),
            ("J2", "B", "#8c8b86", "S-DRK J=2, one call per list, no X (= Chao1)", "--"),
            ("J2x", 10, "#2a78d6", "S-DRK J=2, 10 lists, with X", "-"),
            ("J3", 10, "#1baf7a", "S-DRK J=3, 10 lists, no X", "-"),
            ("true_pi", None, "#6250d6", "IPW, true pi (check)", ":")]
# D(tB): color = method (fixed categorical order), one row per horizon t; bands = 10-90% of sub-runs
D_METHODS = [("D{t}_J2|10", "#2a78d6", "S-DRK J=2, 10 lists (no X)", True),
             ("D{t}_J2|2", "#eb6834", "S-DRK J=2, 2 lists (no X)", False),
             ("D{t}_knowsum", "#1baf7a", "KnowSum (N_obs + SGT, k = 8)", True)]
TH = (2, 4, 11)
YL = 1.6

for tag in TAGN:
    # N figure
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.8), squeeze=False)
    for i, q in enumerate(QN):
        for j, pn in enumerate(PN):
            ax = axs[i, j]
            rs = sorted((r for r in R[q] if r["mapping"] == tag and r["pool"] == pn), key=lambda r: r["B"])
            x = [r["B"] for r in rs]
            ax.axhline(1, color=INK, lw=1, ls="--")
            ref = [r["N_ref"] for r in rs]
            band = [r.get(key("J3", 10, r["B"])) for r in rs]
            ax.fill_between(x, [b["q10"] / n for b, n in zip(band, ref)],
                            [min(b["q90"] / n, 1.6) for b, n in zip(band, ref)], color="#1baf7a", alpha=0.12, lw=0)
            for k, K, col, lab, ls in N_CURVES:
                y = [r[k if K is None else key(k, K, r["B"])]["med"] / n for r, n in zip(rs, ref)]
                ax.plot(x, [min(v, 1.6) for v in y], color=col, lw=1.8, ls=ls, marker="o", ms=3, label=lab)
            ax.set_ylim(0, 1.6)
            ax.set_ylabel("median estimate / N_ref", fontsize=8)
            ax.set_title(f"{QN[q]}, {PN[pn]} pool, {TAGN[tag]}: N_ref {rs[0]['N_ref']}", fontsize=8.5, color=INK,
                         loc="left")
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7); ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.set_xlabel("budget B: total calls", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color="#1baf7a", alpha=0.12)); l.append("band: 10-90%, J=3, 10 lists")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Population size N with K exchangeable lists (Dulce Rubio & Kennedy identification), Qwen3-4B.\n"
                 "Same B calls split into K lists; median of 50 sub-runs / N_ref. X = one random item per type.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(f"figures/multilist_N{tag}.png", dpi=160)
    print(f"figures/multilist_N{tag}.png")

    # D figure: rows = horizon t, columns = (question, pool)
    cols = [(q, pn) for q in QN for pn in PN]
    fig, axs = plt.subplots(len(TH), len(cols), figsize=(19, 9.6), squeeze=False, sharey=True)
    for i, t in enumerate(TH):
        for j, (q, pn) in enumerate(cols):
            ax = axs[i, j]
            rs = sorted((r for r in R[q] if r["mapping"] == tag and r["pool"] == pn), key=lambda r: r["B"])
            x = [r["B"] for r in rs]
            tr = [r["D_true"][str(t)] for r in rs]
            ax.axhline(1, color=INK, lw=1, ls="--")
            for k, col, lab, band in D_METHODS:
                kk = k.format(t=t)
                if band:
                    ax.fill_between(x, [max(r[kk]["q10"] / d, 0) for r, d in zip(rs, tr)],
                                    [min(r[kk]["q90"] / d, YL) for r, d in zip(rs, tr)], color=col, alpha=0.10, lw=0)
                ax.plot(x, [min(r[kk]["med"] / d, YL) for r, d in zip(rs, tr)], color=col, lw=1.8, marker="o",
                        ms=3, label=lab)
            ax.set_ylim(0, YL)
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=6.5, rotation=45)
            ax.minorticks_off(); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"{QN[q]}, {PN[pn]} pool", fontsize=8.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"D({t}B): estimate / truth", fontsize=8.5)
            if i == len(TH) - 1:
                ax.set_xlabel("budget B", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.12)); l.append("bands: 10-90% of sub-runs")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Extrapolation D(tB), the expected distinct ideas in tB calls, from B calls ({TAGN[tag]}). Rows: t = 2, 4, 11 "
                 "(t = 11 is KnowSum's default horizon, 10x more calls).\nMedian of 50 sub-runs / truth; values clipped to "
                 f"[0, {YL}].", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(f"figures/multilist_D{tag}.png", dpi=150)
    print(f"figures/multilist_D{tag}.png")
