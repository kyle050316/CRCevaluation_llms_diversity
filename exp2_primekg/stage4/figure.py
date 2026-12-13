"""Stage 4, step 3: summary tables and the figure, from results/point.csv, results/boot.csv and results/calibration.json.

Estimate = mean over the 8 bucket choices on the full data. Error bars and bias / sd / RMSE come from the resamples of
drugs (relative error of each resample against the truth of that resample; 2.5 to 97.5 percentile).
Score of a method = mean relative RMSE (%) of precision and of recall, LLM models and RotatE models weighted equally.

usage: python -I stage4/figure.py
writes results/summary.csv (one row per method x model x quantity), results/summary_methods.csv,
       figures/stage4_p2_memory.png and .pdf
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
NM = {"Q14": "Qwen-14B, approved", "Q14W": "Qwen-14B, all uses", "L8M": "Llama-8B", "KR5": "RotatE, top 5", "KR10": "RotatE, top 10", "KR25": "RotatE, top 25"}
# method -> (label, rows of the csv it is read from, suffix of the TP / D columns)
METHODS = {"naive": ("Naive: union of the two lists", "final", "naive"), "popularity": ("CRC, popularity", "popularity", "est"),
           "pop_lit": ("CRC, + literature count", "pop_lit", "est"), "final": ("CRC, + disease-term facts (kept)", "final", "est"),
           "final_shared": ("kept features, one q for all models", "final", "shared")}
SHOW = ["naive", "popularity", "pop_lit", "final"]
COL = {"naive": "#8a8a8a", "popularity": "#84b9f3", "pop_lit": "#257de0", "final": "#0e3d7e"}   # gray + one blue ramp, light to dark
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
rms = lambda v: float(np.sqrt((np.asarray(v) ** 2).mean()))


def rel(d, method, m, what):
    """relative error (%) of precision ('P'), recall ('R') or the number of true pairs ('N') in every row of d"""
    suf = METHODS[method][2]
    if what == "N":
        return 100 * (d["N_naive" if suf == "naive" else "N_est"] / d.N_true - 1)
    tp = d[f"TP_{suf}_{m}"] / d[f"TP_true_{m}"]
    return 100 * (tp - 1) if what == "P" else 100 * (tp / (d[f"D_{suf}_{m}"] / d[f"D_true_{m}"]) - 1)


def summary(pt, bt):
    rows, meth = [], []
    for k, (lab, src, suf) in METHODS.items():
        p, b = pt[pt.method == src], bt[bt.method == src]; sc = {}
        for m in MODELS:
            for what, name in (("P", "precision"), ("R", "recall")):
                truth = 100 * (p[f"TP_true_{m}"] / (p[f"M_{m}"] if what == "P" else p[f"D_true_{m}"])).mean()
                e, eb = rel(p, k, m, what), rel(b, k, m, what)
                rows.append(dict(method=k, label=lab, model=m, quantity=name, truth=truth, estimate=truth * (1 + e.mean() / 100), rel_err=e.mean(),
                                 boot_bias=eb.mean(), boot_sd=eb.std(), boot_rmse=rms(eb), lo=np.percentile(eb, 2.5), hi=np.percentile(eb, 97.5)))
                sc.setdefault(what + ("_KR" if m.startswith("KR") else "_LLM"), []).append(rms(eb))
        nb = rel(b, k, None, "N")
        meth.append(dict(method=k, label=lab, N_rel_err=rel(p, k, None, "N").mean(), N_boot_bias=nb.mean(), N_boot_sd=nb.std(),
                         **{"rmse_" + a: float(np.mean(v)) for a, v in sc.items()}, score=float(np.mean([np.mean(v) for v in sc.values()]))))
    return pd.DataFrame(rows), pd.DataFrame(meth)


def style(ax):
    ax.grid(color=GRID, lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, colors=INK2)


def forest(ax, s, quantity, title, labels):
    ticks = []
    for i, m in enumerate(MODELS):
        y0 = (len(MODELS) - 1 - i) * (len(SHOW) + 1.5); ticks.append(y0)
        for j, k in enumerate(SHOW):
            r = s[(s.method == k) & (s.model == m) & (s.quantity == quantity)].iloc[0]; y = y0 + (len(SHOW) - 1) / 2 - j
            ax.plot([r.lo, r.hi], [y, y], color=COL[k], lw=2.0, solid_capstyle="round")
            ax.plot(r.rel_err, y, "o", ms=6, color=COL[k], mec="white", mew=1.0)
    ax.axvline(0, color=INK, lw=1.0); ax.set_yticks(ticks)
    t = s[(s.method == "final") & (s.quantity == quantity)].set_index("model").truth
    ax.set_yticklabels([f"{NM[m]}\n({t[m]:.1f}%)" for m in MODELS] if labels else [f"({t[m]:.1f}%)" for m in MODELS], fontsize=9, color=INK)
    ax.set_xlabel(f"relative error of {quantity} (%)", color=INK2); ax.set_title(title, loc="left", fontsize=11, color=INK)
    style(ax); ax.grid(axis="y", visible=False)


if __name__ == "__main__":
    pt, bt = pd.read_csv(HERE / "results/point.csv"), pd.read_csv(HERE / "results/boot.csv")
    s, meth = summary(pt, bt)
    s.round(3).to_csv(HERE / "results/summary.csv", index=False); meth.round(3).to_csv(HERE / "results/summary_methods.csv", index=False)
    pd.set_option("display.width", 220)
    print(meth.round(1).to_string(index=False))
    print(s[s.method == "final"].pivot(index="model", columns="quantity", values=["truth", "estimate", "rel_err", "boot_sd", "lo", "hi"]).reindex(MODELS).round(2).to_string())
    f = pt[pt.method == "final"]
    print("patterns (mean over the 8 bucket choices): 11 = %.0f, 10 = %.0f, 01 = %.0f, 00 = %.0f" % (f.n11.mean(), f.n10.mean(), f.n01.mean(), f.n00.mean()))
    print("by number of papers outside list 1 (true / estimated):", {k: "%.0f / %.0f" % (f[f"S{k}_true"].mean(), f[f"S{k}_est"].mean()) for k in ("0", "1_3", "4_19", "20")})
    print("models refitted (of 8 bucket choices):", {m: int(f[f"refit_{m}"].sum()) for m in MODELS})

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), gridspec_kw={"width_ratios": [1, 1.12], "height_ratios": [1, 1.25]})
    cal = json.load(open(HERE / "results/calibration.json"))

    ax = axes[0, 0]                 # (a) is the fitted capture probability right? all true pairs, 10 equal groups by pi-hat
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls="--")
    for k in SHOW[1:]:
        b = cal[k]["bins"]
        ax.plot([x["pi_hat"] for x in b], [x["captured"] for x in b], "o-", color=COL[k], ms=5.5, lw=1.8, mec="white", mew=0.9)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"estimated capture probability $\hat\pi(Z)$", color=INK2); ax.set_ylabel("share of true pairs on a list", color=INK2)
    ax.set_title(r"(a) calibration of $\hat\pi$, all true pairs", loc="left", fontsize=11, color=INK); style(ax)

    ax = axes[0, 1]                 # (b) share of a model's correct pairs that the lists hold: what the method assumes vs the truth
    ax.plot([0.55, 1], [0.55, 1], color=INK2, lw=0.9, ls="--")
    for k in SHOW:
        src, suf = METHODS[k][1], METHODS[k][2]; p = pt[pt.method == src]
        for m in MODELS:
            ax.plot((p[f"TP_naive_{m}"] / p[f"TP_true_{m}"]).mean(), (p[f"TP_naive_{m}"] / p[f"TP_{suf}_{m}"]).mean(), "^" if m.startswith("KR") else "o",
                    color=COL[k], ms=7.5, mec="white", mew=0.9, zorder=3)
        ax.plot((p.N_naive / p.N_true).mean(), (p.N_naive / (p.N_naive if suf == "naive" else p.N_est)).mean(), "s", color=COL[k], ms=7.5, mec=INK, mew=0.9, zorder=4)
    ax.set_xlim(0.55, 1.02); ax.set_ylim(0.55, 1.02)
    ax.set_xlabel("actual share of the correct pairs on a list", color=INK2); ax.set_ylabel("share the estimator assumes", color=INK2)
    ax.set_title("(b) correct pairs of each model: captured share", loc="left", fontsize=11, color=INK)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, mec="white", ms=7.5, label="LLM models"), Line2D([], [], marker="^", ls="", color=INK2, mec="white", ms=7.5, label="RotatE models"),
                       Line2D([], [], marker="s", ls="", color=INK2, mec=INK, ms=7.5, label="all true pairs")], frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    style(ax)

    forest(axes[1, 0], s, "precision", "(c) precision of each model", True)
    forest(axes[1, 1], s, "recall", "(d) recall of each model", False)
    fig.legend(handles=[Line2D([], [], color=COL[k], lw=2.2, marker="o", ms=6, mec="white", label=METHODS[k][0]) for k in SHOW],
               loc="lower center", ncol=4, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=1.5, h_pad=1.6)
    fig.savefig(HERE / "figures/stage4_p2_memory.pdf"); fig.savefig(HERE / "figures/stage4_p2_memory.png", dpi=150)
    print("saved figure")
