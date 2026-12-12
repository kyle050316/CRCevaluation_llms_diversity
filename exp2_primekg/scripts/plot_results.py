"""Figures for Exp 3 (run with a Python that has matplotlib, e.g. ~/Downloads/crc_codex_exp1/.venv).

fig1_main.png      main setting BXold + LR, probe Z: estimates with bootstrap CIs vs truth, per builder
fig2_mae.png       error of each estimator for every list pair, base vs probe Z
fig3_why_probe.png why the probe helps: capture by probe quartile, and the capture-pattern mix of builders' true hits
fig4_probe_loo.png shared IPW error when Z has no probe, only the Qwen probe, only the Llama probe, or both
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results/figs"
plt.rcParams.update({
    "font.family": ["DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 200,
})
INK, INK2, GRAY = "#0b0b0b", "#52514e", "#b9b8b2"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4
EST = [("ipw", "Shared IPW (one π for all models)"), ("ipw_h", "Model-specific IPW"),
       ("union", "Union scoring"), ("chapman", "Chapman (no Z)")]
LLM, KGE = ["Q14", "Q14W", "L8M"], ["KR5", "KR10", "KR25"]
BNAME = {"Q14": "Qwen-14B from memory", "Q14W": "Qwen-14B listing all uses", "L8M": "Llama-8B from memory",
         "KR5": "RotatE top 5", "KR10": "RotatE top 10", "KR25": "RotatE top 25"}


def load(tag):
    return pd.read_csv(RES / f"{tag}_summary.csv")


def sel(df, a, b, builder, est):
    r = df[(df.A == a) & (df.B == b) & (df.builder == builder) & (df.estimator == est)]
    return r.iloc[0]


def fig1():
    df = load("main_probe")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, group, title in [(axes[0], LLM, "Evaluated LLMs"), (axes[1], KGE, "Evaluated RotatE (KGE) models")]:
        for i, bn in enumerate(group):
            y0 = (len(group) - 1 - i) * 5
            tr = sel(df, "BXold", "LR", bn, "ipw").truth * 100
            ax.plot([tr, tr], [y0 - 2.1, y0 + 2.1], color=INK, lw=2, zorder=3, solid_capstyle="round")
            for j, (e, lab) in enumerate(EST):
                r = sel(df, "BXold", "LR", bn, e)
                y = y0 + 1.5 - j
                ax.plot([r.ci_lo * 100, r.ci_hi * 100], [y, y], color=S[j], lw=2, solid_capstyle="round", zorder=4)
                ax.plot(r.prec * 100, y, "o", ms=6.5, color=S[j], mec="#fcfcfb", mew=1.5, zorder=5,
                        label=lab if i == 0 else None)
        ax.set_yticks([(len(group) - 1 - i) * 5 for i in range(len(group))])
        ax.set_yticklabels([f"{BNAME[b]}\ntruth {sel(df, 'BXold', 'LR', b, 'ipw').truth * 100:.1f}%" for b in group])
        ax.set_ylim(-3, (len(group) - 1) * 5 + 3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("precision (%)")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].plot([], [], color=INK, lw=2, label="truth")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Main result: list A = PubTator (before 2004), list B = Llama-8B reading abstracts; Z = base features + two probes\n"
                 "dot = estimate, bar = drug-level bootstrap 95% interval, black line = truth", x=0.01, y=0.985, ha="left", fontsize=11,
                 color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.subplots_adjust(top=0.80)
    fig.savefig(FIG / "fig1_main.png")


def fig2():
    base, probe = load("main_base"), load("main_probe")
    pairs = [("BXold", "LR"), ("BXold", "MR"), ("BX3", "LR"), ("LR", "MR"), ("BXold", "QM"), ("LR", "QM"), ("MR", "QM")]
    pname = {"BXold": "PubTator≤2004", "BX3": "PubTator≥3 papers", "LR": "Llama reads abstracts", "MR": "Mistral reads abstracts",
             "QM": "Qwen from memory"}
    rows, labels = [], []
    for a, b in pairs:
        for df, z in [(base, "base Z"), (probe, "probe Z")]:
            sub = df[(df.A == a) & (df.B == b)]
            if sub.empty:
                continue
            row = []
            for grp, rel in [(LLM, False), (KGE, True)]:
                for e, _ in EST:
                    s = sub[(sub.estimator == e) & sub.builder.isin(grp)]
                    err = (s.err / s.truth * 100) if rel else s.err * 100
                    row.append(np.abs(err).mean())
            rows.append(row); labels.append(f"{pname[a]} + {pname[b]} ({z})")
    M = np.array(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.42 * len(rows) + 2.2))
    for k, (ax, title, unit) in enumerate([(axes[0], "Evaluated LLMs: mean absolute error (points)", ""),
                                           (axes[1], "RotatE: mean relative error (%)", "")]):
        X = M[:, 4 * k:4 * k + 4]
        vmax = np.nanpercentile(X, 95)
        ax.imshow(np.minimum(X, vmax), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#f4f8fd", "#9ec5f4", "#2a78d6", "#104281"]), aspect="auto", vmin=0, vmax=vmax)
        for i in range(X.shape[0]):
            for j in range(4):
                v = X[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                        color="#fcfcfb" if v > 0.55 * vmax else INK)
        ax.set_xticks(range(4)); ax.set_xticklabels([l.split(" (")[0] for _, l in EST], fontsize=9)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels if k == 0 else [], fontsize=8.5)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(1, len(labels)):
            if labels[i].split(" (")[0] != labels[i - 1].split(" (")[0]:
                ax.axhline(i - 0.5, color="#fcfcfb", lw=3)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.xaxis.tick_top()
    fig.suptitle("Error for every list pair (lighter is better; truth from PrimeKG)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "fig2_mae.png")


def fig3():
    d = json.load(open(FIG / "fig_data.json"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    q = d["quartiles"]; x = np.arange(1, 5)
    series = [("inA", "captured by list A"), ("inB", "captured by list B"), ("neither", "missed by both lists"), ("hit_Q14", "output by Qwen-14B")]
    lc = [S[1], S[2], "#8a8983", "#6250d6"]
    for j, (k, lab) in enumerate(series):
        yv = [r[k] * 100 for r in q]
        ax.plot(x, yv, "-o", color=lc[j], lw=2, ms=7, mec="#fcfcfb", mew=1.5, label=lab)
        ax.text(4.12, yv[-1], lab, va="center", fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
    ax.set_xlim(0.8, 5.3); ax.set_ylim(0, 80)
    ax.set_xlabel("probe score (how strongly the LLM rates the pair as an indication)"); ax.set_ylabel("share of true edges in the group (%)")
    ax.set_title("True edges by probe-score quarter", loc="left", color=INK, fontsize=11)
    ax = axes[1]
    P = d["patterns"]
    order = [("T", "all true edges"), ("Q14", "Qwen-14B correct edges"), ("Q14W", "Qwen-14B all uses"), ("L8M", "Llama-8B correct edges"),
             ("T_heldout", "all true edges of held-out drugs"), ("KR5", "RotatE top 5 correct"), ("KR10", "RotatE top 10"), ("KR25", "RotatE top 25")]
    segs = [("both", "in both A and B", S[0]), ("A_only", "A only", S[1]), ("B_only", "B only", S[2]),
            ("neither", "in neither (union scoring counts it as wrong)", GRAY)]
    for i, (k, lab) in enumerate(order):
        left = 0
        yy = len(order) - 1 - i + (0 if i < 4 else -0.4)
        for sk, sl, c in segs:
            w = P[k][sk] * 100
            ax.barh(yy, w - 0.4, left=left + 0.2, height=0.72, color=c, label=sl if i == 0 else None)
            if w > 6:
                ax.text(left + w / 2, yy, f"{w:.0f}", ha="center", va="center", fontsize=8.5,
                        color="#fcfcfb" if c != GRAY else INK)
            left += w
        ax.text(-1.5, yy, f"{lab} ({P[k]['n']})", ha="right", va="center", fontsize=9, color=INK2)
    ax.set_yticks([]); ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
    ax.set_xlabel("share (%)")
    ax.set_title("Capture of true edges by the two lists (BXold + LR)", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Why add probes: list capture and the outputs of evaluated LLMs both concentrate on \"well-known\" pairs (this figure uses the truth; illustration only)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.subplots_adjust(left=0.06, wspace=0.55, top=0.85)
    fig.savefig(FIG / "fig3_why_probe.png")


def fig4():
    runs = [("main_base", "Z without probes"), ("loo_qwen7", "only the Qwen-7B probe"), ("loo_llama8", "only the Llama-8B probe"),
            ("main_probe", "both probes")]
    dfs = {t: load(t) for t, _ in runs if (RES / f"{t}_summary.csv").exists()}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    blds = LLM + KGE
    for ax, (a, b, title) in zip(axes, [("BXold", "LR", "list B = Llama-8B reads abstracts"), ("BXold", "MR", "list B = Mistral-7B reads abstracts")]):
        for i, bn in enumerate(blds):
            y0 = len(blds) - 1 - i
            for j, (t, lab) in enumerate(runs):
                if t not in dfs:
                    continue
                r = sel(dfs[t], a, b, bn, "ipw")
                y = y0 + 0.27 - 0.18 * j
                ax.plot([(r.ci_lo - r.truth) * 100, (r.ci_hi - r.truth) * 100], [y, y], color=S[j], lw=2,
                        solid_capstyle="round")
                ax.plot(r.err * 100, y, "o", ms=6, color=S[j], mec="#fcfcfb", mew=1.3, label=lab if i == 0 else None)
        ax.axvline(0, color=INK, lw=1.2)
        ax.axhline(2.5, color=GRAY, lw=0.8, ls=(0, (3, 3)))
        ax.set_yticks(range(len(blds))); ax.set_yticklabels([BNAME[b] for b in blds][::-1])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("shared IPW error = estimate − truth (points)")
        ax.set_title(f"list A = PubTator≤2004, {title}", loc="left", fontsize=10.5, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Probe leave-one-out: do the results hold without the probe from the same model as list B or the evaluated model?\ndot = error, bar = 95% interval minus truth (covers when it spans 0)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.subplots_adjust(top=0.80)
    fig.savefig(FIG / "fig4_probe_loo.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f()
    print("figures in", FIG)
