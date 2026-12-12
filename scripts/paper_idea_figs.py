"""Figures for the write-up (Overleaf, Experiment 3), from data/paper_idea_check.json (scripts/paper_idea_check.py),
data/overlap_check_claude.json (scripts/diagnose_overlap.py claude) and data/claude_pair/q1_differences_thr20.json
(scripts/idea_differences.py), plus the gpt-6.2-sol / claude-opus-5-5 pools in data/claude_pair.

  exp3_qwen.pdf     Qwen3-4B default pools, cut 0.08: estimate / truth against the budget for N (left column) and
                    for theta_t = D(tB), t = 2, 4, 11
  exp3_pair.pdf     gpt-6.2-sol vs claude-opus-5-5 at cut 0.20: (a) distinct and shared ideas against calls, with
                    extrapolation and lower bounds; (b) check of the shared-count estimators; (c) theme shares

usage (from the repository root): .venv/bin/python -I scripts/paper_idea_figs.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_overlap import PAIRS20, load_pair, sdrk  # noqa: E402
from diagnose_total_overlap import chao_N, shared_terms  # noqa: E402
from estimate_total import caught, j2  # noqa: E402
from scipy.special import gammaln  # noqa: E402

OUT = Path(sys.argv[1])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans"})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
C = {"union": "#898781", "chapman": "#1baf7a", "crc2": "#86b6ef", "crc5": "#2a78d6", "knowsum": "#eb6834",
     "true_pi": "#6250d6"}
LAB = {"union": "Naive", "chapman": "Chapman", "crc2": "CRC, 2 lists", "crc5": "CRC, 5 lists",
       "knowsum": "KnowSum", "true_pi": r"CRC-IPW, true $\pi$"}
QN = {"q1": "Q1: uses of an LLM", "q2": "Q2: why LLM reasoning fails"}


def seen_prob(k, M, b):
    """P(a type caught by k of M calls appears in b calls drawn without replacement), as plot_pair_curves.py."""
    k = np.asarray(k, float)
    out = np.ones_like(k)
    ok = M - k >= b
    out[ok] = 1 - np.exp(gammaln(M - k[ok] + 1) - gammaln(M - k[ok] - b + 1) - gammaln(M + 1) + gammaln(M - b + 1))
    return out


def style(ax):
    ax.grid(color=GRID, lw=0.7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


R = [r for r in json.load(open("data/paper_idea_check.json")) if r["mapping"] == "_thr08"]
Bs = sorted({r["B"] for r in R})


def series(q, key, stat="med"):
    rows = sorted([r for r in R if r["q"] == q], key=lambda r: r["B"])
    return np.array([r[key][stat] for r in rows])


def line(ax, q, key, col, band=False, ls="-", ylim=None):
    x = np.arange(len(Bs))
    if band:
        lo, hi = series(q, key, "q10"), series(q, key, "q90")
        if ylim:
            lo, hi = np.clip(lo, *ylim), np.clip(hi, *ylim)
        ax.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0)
    ax.plot(x, series(q, key), "o" + ls, color=col, ms=4, lw=1.7, mec="white", mew=0.7)


def budget_axis(ax):
    ax.set_xticks(np.arange(len(Bs)))
    ax.set_xticklabels([str(b) for b in Bs])
    ax.axhline(1, color=INK, lw=0.9, ls="--")


# ---------- exp3_qwen: N (left column) and theta_t, t = 2, 4, 11 ----------
fig, axes = plt.subplots(2, 4, figsize=(10.5, 2.85))
for i, q in enumerate(("q1", "q2")):
    ax = axes[i, 0]
    line(ax, q, "N|union", C["union"])
    line(ax, q, "N|chapman", C["chapman"])
    line(ax, q, "N|crc2", C["crc2"], band=True, ylim=(0, 2))
    line(ax, q, "N|true_pi", C["true_pi"], ls="--")
    ax.set_ylim(0, 2)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    N = R[[r["q"] for r in R].index(q)]["truth"]["N"]
    ax.set_title(f"{q.upper()}, $N$ = {N:.0f}", loc="left", fontsize=10.5, color=INK)
    ax.set_ylabel("estimate / truth", color=INK2)
    for j, t in enumerate((2, 4, 11), start=1):
        ax = axes[i, j]
        line(ax, q, f"D{t}|union", C["union"])
        line(ax, q, f"D{t}|chapman", C["chapman"])
        line(ax, q, f"D{t}|crc2", C["crc2"])
        line(ax, q, f"D{t}|knowsum", C["knowsum"], band=True, ylim=(0, 1.8))
        line(ax, q, f"D{t}|crc5", C["crc5"], band=True, ylim=(0, 1.8))
        ax.set_ylim(0, 1.8)
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.set_title(f"{q.upper()}, $t$ = {t}", loc="left", fontsize=10.5, color=INK)
    for ax in axes[i]:
        budget_axis(ax)
        ax.set_xticklabels(["100", "200", "400", "800", "1.6k", "3.2k"], fontsize=8)
        style(ax)
        if i == 1:
            ax.set_xlabel("budget $B$ (calls)", color=INK2, fontsize=9)
keys = ["union", "chapman", "crc2", "crc5", "knowsum", "true_pi"]
fig.legend(handles=[Line2D([], [], color=C[k], lw=2, marker="o", ms=5, mec="white", ls="--" if k == "true_pi" else "-",
                           label=LAB[k]) for k in keys],
           loc="lower center", ncol=6, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8, h_pad=0.8)
fig.savefig(OUT / "exp3_qwen.pdf")
fig.savefig(OUT / "exp3_qwen.png", dpi=150)

# ---------- exp3_pair: gpt-6.2-sol vs claude-opus-5-5, cut 0.20 ----------
d, sa, sb, _, _ = PAIRS20["claude"]
T, P = load_pair(d, "_thr20")
M = min(len(P[sa]), len(P[sb]))
Pm, Pn = P[sa][:M], P[sb][:M]
km, kn = caught(Pm, M, T), caught(Pn, M, T)
rng = np.random.default_rng(29)
perms = [rng.permutation(M) for _ in range(20)]
CM = {"gpt": "#2a78d6", "opus": "#eb6834", "shared": "#52514e"}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.5), gridspec_kw={"width_ratios": [1.15, 0.95, 1.0]})

ax = axes[0]
bs = np.unique(np.round(np.geomspace(1, M, 40)).astype(int))
TT = np.linspace(1, 4, 31)
ends = {}
for key, k, Pc in (("gpt", km, Pm), ("opus", kn, Pn)):
    obs = [seen_prob(k[k > 0], M, b).sum() for b in bs]
    n = int((k > 0).sum())
    N2 = np.mean([sdrk(Pc, 10, T, p)["inf"] for p in perms])
    ax.plot(bs, obs, color=CM[key], lw=2)
    ax.plot(TT * M, N2 * (1 - (1 - n / N2) ** TT), color=CM[key], lw=2, ls="--")
    ends[key] = chao_N(k, M)
both = (km > 0) & (kn > 0)
obs = [(seen_prob(km[both], M, b) * seen_prob(kn[both], M, b)).sum() for b in bs]


def direct_parts(perm, K=10):
    Ra, Rb = caught(Pm, K, T, perm), caught(Pn, K, T, perm)
    ns = int(((Ra > 0) & (Rb > 0)).sum())
    return ns, [ns / j2(np.bincount(Rx[(o > 0) & (Rx > 0)], minlength=4), ns, K) for Rx, o in ((Ra, Rb), (Rb, Ra))]


parts = [direct_parts(p) for p in perms[:5]]
ext = [np.mean([ns * np.prod([(1 - (1 - x) ** t) / x for x in g]) for ns, g in parts]) for t in TT]
s_, A, D_, E = shared_terms(km, kn, M)
ends["shared"] = s_ + A + D_ + E
ax.plot(bs, obs, color=CM["shared"], lw=2)
ax.plot(TT * M, ext, color=CM["shared"], lw=2, ls="--")
for key, y in ends.items():
    ax.plot([M * 7, M * 9], [y, y], color=CM[key], lw=3.2, solid_capstyle="butt")
    ax.annotate(f"≥ {y:,.0f}", (M * 10.5, y), fontsize=8.5, color=INK2, va="center")
ax.axvline(M, color=GRID, lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1, 10, 100, M, 8 * M]); ax.set_xticklabels(["1", "10", "100", f"{M}", "∞"], fontsize=9)
ax.minorticks_off()
ax.set_xlim(1, M * 40); ax.set_ylim(1, 9000)
ax.set_xlabel("calls per model (20 ideas each)", color=INK2)
ax.set_ylabel("distinct ideas", color=INK2)
ax.set_title("(a) ideas of each model and shared", loc="left", fontsize=10.5, color=INK)
style(ax); ax.grid(axis="x", visible=False)
ax.legend(handles=[Line2D([], [], color=CM["gpt"], lw=2, label="GPT-6.2-sol"),
                   Line2D([], [], color=CM["opus"], lw=2, label="Claude Opus 5.5"),
                   Line2D([], [], color=CM["shared"], lw=2, label="both")],
          frameon=False, fontsize=8, loc="upper left", handlelength=1.4, borderaxespad=0.2)

ax = axes[1]
ov = [r for r in json.load(open("data/overlap_check_claude.json")) if r["mapping"] == "_thr20"][0]
bb = [b["B"] for b in ov["budgets"]]
x = np.arange(len(bb))
SHOW = [("obs|2", "Naive", C["union"], False), ("sdrk2|2", "CRC, 2 lists", C["crc2"], False),
        ("sdrk10d|2", "CRC, 10 lists, direct", C["crc5"], True), ("knowsum|2", "KnowSum", C["knowsum"], True)]
for key, lab, col, band in SHOW:
    v = [b["est"][key]["cap"] for b in ov["budgets"]]
    if band:
        ax.fill_between(x, [u["ratio_q10"] for u in v], [u["ratio_q90"] for u in v], color=col, alpha=0.16, lw=0)
    ax.plot(x, [u["ratio_med"] for u in v], "o-", color=col, ms=4, lw=1.7, mec="white", mew=0.7, label=lab)
ax.axhline(1, color=INK, lw=0.9, ls="--")
ax.set_xticks(x); ax.set_xticklabels([str(b) for b in bb])
ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1, 1.5])
ax.set_xlabel("budget $B$ (calls per model)", color=INK2)
ax.set_ylabel("estimate / truth", color=INK2)
ax.set_title("(b) shared ideas at $t$ = 2: check", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", handlelength=1.4, borderaxespad=0.2, labelspacing=0.25)
style(ax)

ax = axes[2]
th = {t["theme"]: t for t in json.load(open("data/claude_pair/q1_differences_thr20.json"))["themes"]}
NAMES = [(6, "Health"), (9, "Legal contracts"), (11, "Personal notes"), (7, "Interview practice"),
         (2, "Trip and project plans"), (3, "Exhibit, internal-doc Q&A"), (14, "Survey analysis"),
         (13, "Invoice extraction"), (1, "Customer support"), (12, "Translation")]
y = np.arange(len(NAMES))[::-1]
h = 0.38
ax.barh(y + h / 2, [100 * th[i]["share_m"] for i, _ in NAMES], h, color=CM["gpt"], label="GPT-6.2-sol")
ax.barh(y - h / 2, [100 * th[i]["share_n"] for i, _ in NAMES], h, color=CM["opus"], label="Claude Opus 5.5")
ax.set_yticks(y); ax.set_yticklabels([nm for _, nm in NAMES], fontsize=9)
ax.set_xlim(0, 12.5)
ax.set_xlabel("share of the model's ideas (%)", color=INK2)
ax.set_title("(c) themes", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.36))
style(ax); ax.grid(axis="y", visible=False)
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "exp3_pair.pdf")
fig.savefig(OUT / "exp3_pair.png", dpi=150)
print({k: round(v, 1) for k, v in ends.items()}, "shared at M:", int(both.sum()),
      "theta2:", {k: round(float(v), 1) for k, v in zip(("cap2_direct_mean5",), [ext[np.argmin(abs(TT - 2))]])})
