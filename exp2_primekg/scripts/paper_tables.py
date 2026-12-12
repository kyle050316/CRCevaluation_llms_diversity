"""Tables (LaTeX rows) and the figure for the write-up, from results/two_final_summary.csv,
results/two_final_detail.json and results/pi_accuracy.json.

usage: [TAG=two_v2] ~/Downloads/crc_codex_exp1/.venv/bin/python -I scripts/paper_tables.py OUT_DIR
TAG picks the run_two.py output (default two_final, the v1 preprocessing).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
TAG = os.environ.get("TAG", "two_final")
s = pd.read_csv(ROOT / f"results/{TAG}_summary.csv")
info = {(d["A"], d["Z"]): d for d in json.load(open(ROOT / f"results/{TAG}_detail.json"))}
s["grp"] = np.where(s.builder.str.startswith("KR"), "RotatE", "LLM")
s["w2"] = (s.ci2_hi - s.ci2_lo) / s.truth * 100
s["w1"] = (s.ci_hi - s.ci_lo) / s.truth * 100
s["cap_hat"] = [info[(a, z)]["n_pool"] / n * 100 for a, z, n in zip(s.A, s.Z, s.N)]
ZN = {"base": "base", "probe": "+ LLM scores", "lit": "+ popularity", "probe_lit": "+ both"}
ROWS = [("union", None, "Naive"), ("chapman", None, "Chapman"), ("chapman_grp", None, "Stratified Chapman")]
ROWS += [("ipw", z, "CRC-IPW") for z in ZN]
ROWS += [("full_w", z, "CRC full weight (5)") for z in ("base", "lit")]
ROWS += [("ipw_h", z, r"CRC-IPW, $\hat q$ refitted for each $g$") for z in ("base", "lit")]

lines, taus = [], []
for e, z, lab in ROWS:
    t = s[s.estimator == e]
    t = t[t.Z == ("base" if z is None else z)]  # Chapman and Naive do not use Z
    cells = []
    for g in ["LLM", "RotatE"]:
        u = t[t.grp == g]
        cells += [f"${u.rel_err.mean() * 100:+.1f}$", f"{int(u.covers2.sum())}/{len(u)}", f"{u.w2.mean():.0f}"]
    cap = t.groupby("A").cap_hat.mean()
    lines.append(" & ".join([lab, "--" if z is None else ZN[z]] + cells + [f"{cap['BXh2']:.0f} / {cap['BXh1']:.0f}"])
                 + r" \\")
    for a in ["BXh2", "BXh1"]:
        u = t[t.A == a].set_index("builder")
        taus.append(kendalltau(u.prec, u.truth).statistic)
(OUT / "tab_exp2_main.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("Kendall tau, min over all rows and both lists:", min(taus))
print("actual captured share:", {a: info[(a, "base")]["n_pool"] / 8184 * 100 for a in ["BXh2", "BXh1"]})

print("\nwidth and coverage, drug-only vs two-way (CRC-IPW, + popularity):")
t = s[(s.estimator == "ipw") & (s.Z == "lit")]
print(t.groupby("grp").agg(w1=("w1", "mean"), w2=("w2", "mean"), c1=("covers", "sum"), c2=("covers2", "sum"),
                           n=("covers", "size")).round(1).to_string())

# ---------- figure: pi-hat accuracy and per-model errors, list 1 from 1/4 of PubMed ----------
pa = {(r["A"], r["Z"]): r for r in json.load(open(ROOT / "results/pi_accuracy.json"))}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans"})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
ZC = {"base": "#86b6ef", "probe": "#6250d6", "lit": "#2a78d6"}
ZL = {"base": r"base $Z$", "probe": r"$Z$ + LLM scores", "lit": r"$Z$ + popularity"}
NM = {"Q14": "Qwen-14B, approved", "Q14W": "Qwen-14B, all uses", "L8M": "Llama-8B",
      "KR5": "RotatE, top 5", "KR10": "RotatE, top 10", "KR25": "RotatE, top 25"}
A = "BXh2"
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.2]})


def style(ax):
    ax.grid(color=GRID, lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)


# (a) calibration of pi-hat over all true pairs
ax = axes[0]
ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls="--")
for z in ("probe", "base", "lit"):
    b = pa[(A, z)]["bins"]
    ax.plot([x["pi_hat"] for x in b], [x["captured"] for x in b], "o-", color=ZC[z], ms=4.5, lw=1.6, mec="white",
            mew=0.8, label=ZL[z])
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel(r"estimated inclusion probability $\hat\pi(Z)$", color=INK2)
ax.set_ylabel("share of true pairs captured", color=INK2)
ax.set_title(r"(a) calibration of $\hat\pi$, all true pairs", loc="left", fontsize=11, color=INK)
style(ax)

# (b) mean pi-hat over each model's correct pairs vs the share of them captured
ax = axes[1]
ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.9, ls="--")
for z in ZC:
    r = pa[(A, z)]
    for bn, v in r["per_model"].items():
        ax.plot(v["captured"], v["pi_hat"], "^" if bn.startswith("KR") else "o", color=ZC[z], ms=6.5, mec="white",
                mew=0.8)
    ax.plot(r["captured_T"], r["mean_pi_hat_T"], "s", color=ZC[z], ms=7, mec=INK, mew=0.8)
ax.set_xlim(0.5, 1.0); ax.set_ylim(0.5, 1.0)
ax.set_xlabel("actual share captured", color=INK2)
ax.set_ylabel(r"mean of $\hat\pi(Z)$", color=INK2)
ax.set_title(r"(b) $\hat\pi$ for each model's correct pairs", loc="left", fontsize=11, color=INK)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="LLM models"),
                   Line2D([], [], marker="^", ls="", color=INK2, label="RotatE models"),
                   Line2D([], [], marker="s", ls="", color=INK2, mec=INK, label="all true pairs")],
          frameon=False, fontsize=9, loc="lower right")
style(ax)

# (c) relative error of the precision estimate, drug x disease bootstrap intervals
ax = axes[2]
SHOW = [("union", "base", "Naive", "#898781"), ("chapman_grp", "base", "Stratified Chapman", "#1baf7a"),
        ("ipw", "base", "CRC-IPW, " + ZL["base"], ZC["base"]), ("ipw", "probe", "CRC-IPW, " + ZL["probe"], ZC["probe"]),
        ("ipw", "lit", "CRC-IPW, " + ZL["lit"], ZC["lit"])]
t = s[s.A == A]
order = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
ticks = []
for i, bn in enumerate(order):
    y0 = (len(order) - 1 - i) * (len(SHOW) + 1.5)
    ticks.append(y0)
    for j, (e, z, lab, col) in enumerate(SHOW):
        r = t[(t.builder == bn) & (t.estimator == e) & (t.Z == z)].iloc[0]
        y = y0 + (len(SHOW) - 1) / 2 - j
        ax.plot([(r.ci2_lo / r.truth - 1) * 100, (r.ci2_hi / r.truth - 1) * 100], [y, y], color=col, lw=1.8,
                solid_capstyle="round")
        ax.plot(r.rel_err * 100, y, "o", ms=4.5, color=col, mec="white", mew=0.8, label=lab if i == 0 else None)
ax.axvline(0, color=INK, lw=1.0)
ax.set_yticks(ticks)
ax.set_yticklabels([f"{NM[bn]}\n({t[t.builder == bn].truth.iloc[0] * 100:.1f}%)" for bn in order], fontsize=9)
ax.set_xlabel("relative error of precision (%)", color=INK2)
ax.set_title("(c) precision of each model", loc="left", fontsize=11, color=INK)
style(ax); ax.grid(axis="y", visible=False)
fig.legend(handles=[Line2D([], [], color=c, lw=2, marker="o", ms=5, mec="white", label=l) for _, _, l, c in SHOW],
           loc="lower center", ncol=5, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
fig.savefig(OUT / "exp2_pi_forest.pdf")
fig.savefig(OUT / "exp2_pi_forest.png", dpi=150)
print("saved figure")
