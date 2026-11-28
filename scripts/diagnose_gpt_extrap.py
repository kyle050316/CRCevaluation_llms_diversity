"""Extrapolation check on the GPT-6.2-sol data (data/gpt_mech, Q1, 20 ideas per call). CPU only, no API calls.

World: each pool (default = stream G1, random domain = stream H1; 200 calls each) is treated as the generating
distribution. A sub-run draws B calls independently, with replacement, from the pool. A type is caught by a call if
any of the call's ideas maps to it, so p_i = share of the pool's calls containing type i, and the truth is exact:
    theta_t = D(tB) = sum over the pool's types of 1 - (1 - p_i)^(tB).
Estimators of D(tB) per sub-run (no covariates; without X the augmented estimator equals the IPW one):
  S-DRK J=2, K lists (K = 2, 5, 10, B): split the B calls at random into K lists, N_J2 = n + ((K-1)/K) f1^2/(2 f2),
      gamma = n / N_J2, D_hat = N_J2 [1 - (1 - gamma)^t]   (sum over observed types of w_t(gamma))
  KnowSum: n + SGT unseen in (t - 1) B more calls (k = 8), on per-call incidence counts
  Good-Toulmin (t = 2 only): n + f1 - f2 + f3 - ...
Writes data/gpt_mech/extrap_check.json and figures/gpt_extrap.png.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_multilist import sgt
from estimate_total import caught, j2

BUDGETS = (10, 20, 40, 80, 160)
KS = (2, 5, 10, "B")
TS = (2, 4, 11)
REPS = 200
rng = np.random.default_rng(11)


def pools(tag):
    calls = {}
    for line in open(f"data/gpt_mech/q1_types{tag}.jsonl"):
        r = json.loads(line)
        if r["valid"] and r["type_id"] >= 0:
            calls.setdefault(r["stream"], {}).setdefault(r["call_index"], set()).add(r["type_id"])
    T = 1 + max(t for s in calls.values() for c in s.values() for t in c)
    return {s: [np.array(sorted(c)) for _, c in sorted(v.items())] for s, v in calls.items()}, T


def run(pool, T, B):
    M = len(pool)
    inc = np.bincount(np.concatenate(pool), minlength=T)          # calls containing each type
    p = inc / M
    ref = p > 0
    truth = {t: float((1 - (1 - p[ref]) ** (t * B)).sum()) for t in TS}
    acc = {}
    for _ in range(REPS):
        sub = [pool[j] for j in rng.integers(M, size=B)]
        R1 = caught(sub, B, T)                                     # per-call incidence counts
        O = R1 > 0
        n = int(O.sum())
        fa = np.bincount(R1[O])
        e = {f"D{t}|knowsum": sgt(R1, t=t - 1, k=8) for t in TS}
        e["D2|goodtoulmin"] = float(n + sum((-1) ** (r + 1) * fa[r] for r in range(1, len(fa))))
        for K in KS:
            KK = B if K == "B" else K
            if KK > B:
                continue
            RK = R1 if KK == B else caught(sub, KK, T, rng.permutation(B))
            f = np.bincount(RK[O], minlength=4)
            N2 = j2(f, n, KK)
            g = n / N2
            for t in TS:
                e[f"D{t}|sdrk{K}"] = N2 * (1 - (1 - g) ** t)
        for k, v in e.items():
            acc.setdefault(k, []).append(v / truth[int(k[1:k.index("|")])])
    out = {"B": B, "truth": truth, "N_ref": int(ref.sum()), "pool_calls": M}
    for k, v in acc.items():
        v = np.array(v)
        out[k] = {"med": float(np.median(v)), "q10": float(np.quantile(v, .1)), "q90": float(np.quantile(v, .9)),
                  "mean": float(v.mean())}
    return out


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    METHODS = [("sdrk10", "#2a78d6", "S-DRK J=2, 10 lists (no X)", True),
               ("sdrk2", "#eb6834", "S-DRK J=2, 2 lists (no X)", False),
               ("knowsum", "#1baf7a", "KnowSum (N_obs + SGT, k = 8)", True)]
    cols = [(tag, s) for tag in ("_thr08", "_thr12") for s in ("G1", "H1")]
    SN = {"G1": "default prompt", "H1": "random domain"}
    TN = {"_thr08": "dist < 0.08", "_thr12": "dist < 0.12"}
    YL = 1.6
    fig, axs = plt.subplots(len(TS), len(cols), figsize=(14, 9.4), squeeze=False, sharey=True)
    for i, t in enumerate(TS):
        for j, (tag, s) in enumerate(cols):
            ax = axs[i, j]
            rs = [r for r in res[tag][s] if f"D{t}|sdrk10" in r]
            x = [r["B"] for r in rs]
            ax.axhline(1, color=INK, lw=1, ls="--")
            for k, col, lab, band in METHODS:
                kk = f"D{t}|{k}"
                if band:
                    ax.fill_between(x, [max(r[kk]["q10"], 0) for r in rs], [min(r[kk]["q90"], YL) for r in rs],
                                    color=col, alpha=0.10, lw=0)
                ax.plot(x, [min(r[kk]["med"], YL) for r in rs], color=col, lw=1.8, marker="o", ms=3, label=lab)
            ax.set_ylim(0, YL)
            ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x, fontsize=7.5); ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(f"GPT-6.2-sol, Q1, {SN[s]}, {TN[tag]}\npool: 200 calls, {rs[0]['N_ref']:,} types",
                             fontsize=8.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"D({t}B): estimate / truth", fontsize=8.5)
            if i == len(TS) - 1:
                ax.set_xlabel("budget B: calls (20 ideas each)", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.12)); l.append("bands: 10-90% of sub-runs")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Extrapolation check on GPT-6.2-sol: D(tB), the expected distinct ideas in tB calls, from B calls. "
                 "Rows: t = 2, 4, 11.\nTruth from the 200-call pool (calls drawn with replacement); median of "
                 f"{REPS} sub-runs / truth, clipped to [0, {YL}].", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig("figures/gpt_extrap.png", dpi=150)
    print("figures/gpt_extrap.png")


if __name__ == "__main__":
    res = {}
    for tag in ("_thr08", "_thr12"):
        P, T = pools(tag)
        res[tag] = {s: [run(P[s], T, B) for B in BUDGETS] for s in ("G1", "H1")}
        for s in ("G1", "H1"):
            for r in res[tag][s]:
                print(f"{tag} {s} B={r['B']:3d} N_ref={r['N_ref']} " + " | ".join(
                    f"D{t}: " + " ".join(f"{k}={r[f'D{t}|{k}']['med']:.2f}[{r[f'D{t}|{k}']['q10']:.2f},{r[f'D{t}|{k}']['q90']:.2f}]"
                                         for k in ("sdrk2", "sdrk5", "sdrk10", "sdrkB", "knowsum") if f"D{t}|{k}" in r)
                    + (f" gt={r['D2|goodtoulmin']['med']:.2f}" if t == 2 else "") for t in TS), flush=True)
    json.dump(res, open("data/gpt_mech/extrap_check.json", "w"), indent=1)
    plot(res)
