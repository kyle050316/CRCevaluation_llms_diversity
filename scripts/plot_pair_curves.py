"""Two models side by side, Q1: distinct idea types against the number of calls per model, and the types both
produce. Solid: exact expected counts in b of the M pool calls (drawn without replacement). Dashed: extrapolation
to tM calls, t = 1..4 (S-DRK on 10 lists for each model; the direct estimator for the shared types,
docs/overlap_target.md). The thick tick at the right (∞) is the Chao lower bound of the total (t = inf).
Usage: plot_pair_curves.py KIND   (KIND = gpt or claude, diagnose_overlap.PAIRS20)  -> figures/pair_curves_KIND.png
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_overlap import PAIRS20, load_pair, sdrk
from diagnose_total_overlap import shared_terms, chao_N
from estimate_total import caught, j2

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
COLOR = {"G1": "#2a78d6", "K1": "#1baf7a", "C1": "#eb6834", "shared": "#52514e"}
TN = {"_thr12": "dist < 0.12", "_thr20": "dist < 0.20", "_thr25": "dist < 0.25"}
TT = np.linspace(1, 4, 31)
rng = np.random.default_rng(29)


def seen_prob(k, M, b):
    """P(a type caught by k of M calls appears in b calls drawn without replacement)."""
    k = np.asarray(k, float)
    out = np.ones_like(k)
    ok = M - k >= b
    out[ok] = 1 - np.exp(gammaln(M - k[ok] + 1) - gammaln(M - k[ok] - b + 1) - gammaln(M + 1) + gammaln(M - b + 1))
    return out


def direct_parts(Pm, Pn, T, perm, K=10):
    """Shared types seen in both (ns) and each model's S-DRK capture rate among the types the other saw."""
    Ra, Rb = caught(Pm, K, T, perm), caught(Pn, K, T, perm)
    ns = int(((Ra > 0) & (Rb > 0)).sum())
    return ns, [ns / j2(np.bincount(R[(o > 0) & (R > 0)], minlength=4), ns, K) for R, o in ((Ra, Rb), (Rb, Ra))]


kind = sys.argv[1]
d, sa, sb, name, models = PAIRS20[kind]
tags = [t for t in TN if Path(f"{d}/q1_types{t}.jsonl").exists()]
fig, axs = plt.subplots(1, len(tags), figsize=(4.4 * len(tags), 4.6), squeeze=False)
for j, tag in enumerate(tags):
    ax = axs[0, j]
    T, P = load_pair(d, tag)
    M = min(len(P[sa]), len(P[sb]))
    Pm, Pn = P[sa][:M], P[sb][:M]
    km, kn = caught(Pm, M, T), caught(Pn, M, T)
    bs = np.unique(np.round(np.geomspace(1, M, 40)).astype(int))
    perms = [rng.permutation(M) for _ in range(20)]
    curves = {}
    for s, k, Pc, lab in ((sa, km, Pm, models[0]), (sb, kn, Pn, models[1])):
        obs = [seen_prob(k[k > 0], M, b).sum() for b in bs]
        n = int((k > 0).sum())
        N2 = np.mean([sdrk(Pc, 10, T, p)["inf"] for p in perms])
        ext = N2 * (1 - (1 - n / N2) ** TT)
        ax.plot(bs, obs, color=COLOR[s], lw=2, label=lab)
        ax.plot(TT * M, ext, color=COLOR[s], lw=2, ls="--")
        nlb = chao_N(k, M)
        ax.plot([M * 7, M * 9], [nlb, nlb], color=COLOR[s], lw=3)
        curves[s] = (obs, ext, nlb)
    both = (km > 0) & (kn > 0)
    obs = [(seen_prob(km[both], M, b) * seen_prob(kn[both], M, b)).sum() for b in bs]
    parts = [direct_parts(Pm, Pn, T, p) for p in perms[:5]]    # direct estimator, w_t(g) = [1 - (1 - g)^t] / g
    ext = [np.mean([ns * np.prod([(1 - (1 - x) ** t) / x for x in g]) for ns, g in parts]) for t in TT]
    s_, A, D, E = shared_terms(km, kn, M)
    ax.plot(bs, obs, color=COLOR["shared"], lw=2, label="shared by both")
    ax.plot(TT * M, ext, color=COLOR["shared"], lw=2, ls="--")
    ax.plot([M * 7, M * 9], [s_ + A + D + E] * 2, color=COLOR["shared"], lw=3)
    ax.axvline(M, color=GRID, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 10, 100, M, 4 * M, 8 * M]); ax.set_xticklabels(["1", "10", "100", f"{M}", f"{4 * M}", "∞"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s, lab in ((sa, models[0]), (sb, models[1]), ("shared", "shared")):
        y = curves[s][2] if s in curves else s_ + A + D + E
        ax.annotate(f"≥ {y:,.0f}", (M * 9.6, y), fontsize=7.5, color=INK2, va="center")
    ax.set_xlim(1, M * 25); ax.set_ylim(bottom=1)
    ax.set_title(f"{TN[tag]}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("calls per model (20 ideas each)", fontsize=8)
    if j == 0:
        ax.set_ylabel("distinct idea types", fontsize=8)
h, l = axs[0, 0].get_legend_handles_labels()
h += [plt.Line2D([], [], color=INK2, ls="--"), plt.Line2D([], [], color=INK2, lw=3)]
l += ["extrapolated (t = 1-4)", "lower bound of the total (t = ∞)"]
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
fig.suptitle(f"{name}, Q1: distinct ideas and shared ideas against the number of calls per model.\n"
             f"Solid: exact expectation within the {M} pool calls. Dashed: estimated beyond the pool. "
             "Both models share one type mapping per panel.", x=0.01, ha="left", fontsize=10, color=INK)
fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.2, wspace=0.22)
out = f"figures/pair_curves_{kind}.png"
fig.savefig(out, dpi=150)
print(out)
