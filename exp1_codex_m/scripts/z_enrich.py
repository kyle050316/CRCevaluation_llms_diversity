"""Is the problem the pi model (training) or Z (information)?   Pair default: qtext + qmem.

(1) Pattern-model fit: on observed items, are the cross-fitted s10 / s01 / s11 calibrated? (checkable without labels)
(2) More flexible pattern model: gradient boosting instead of logistic regression.
(3) Richer Z with fact-level features available for EVERY pool item without labels:
    nominated by each Llama list (any linked nomination, true or false) and by the rule list.
For each variant: pi-hat for every true fact vs the truth, n00 among g's true positives, precision.

usage: python -I z_enrich.py LINKED_PKL OUT_PREFIX [A B]
"""
import json
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

PKL, OUT = sys.argv[1:3]
A, B = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("qtext", "qmem")
items = pd.read_pickle(PKL).reset_index(drop=True)
y, g = items.label.values == 1, items.g.values == 1
R1, R2 = items[f"R_{A}"].values == 1, items[f"R_{B}"].values == 1
obs = R1 | R2
pattern = np.where(R1 & R2, 2, np.where(R1, 0, 1))
heads = items.h.values
D = int(g.sum())
truth = 100 * (g & y).sum() / D
nom = lambda n: ((items[f"R_{n}"] + items[f"W_{n}"]) > 0).astype(float).values  # noqa: E731
X0 = crc.design(items)
F_llama = np.column_stack([nom("llama"), nom("ltext"), nom("lmem")])
F_rule = nom("struct")[:, None]
variants = {
    "base Z + logistic regression": (X0, "logit"),
    "base Z + gradient boosting": (X0, "gbm"),
    "Z + Llama nominated (fact level)": (np.column_stack([X0, F_llama]), "logit"),
    "Z + Llama + rule list nominated": (np.column_stack([X0, F_llama, F_rule]), "logit"),
    "Z + Qwen same-prompt nominated": (np.column_stack([X0, nom("qwen")[:, None]]), "logit"),
    "Z + all other lists nominated": (np.column_stack([X0, F_llama, F_rule, nom("qwen")[:, None]]), "logit"),
}

uniq = np.unique(heads)
fold_of = dict(zip(uniq, np.random.default_rng(0).integers(0, 5, len(uniq))))
fold = np.array([fold_of[x] for x in heads])


def crossfit(X, target, fit_mask, eval_mask, kind, n_class):
    out = np.full((len(X), n_class), np.nan)
    for k in range(5):
        tr, te = fit_mask & (fold != k), eval_mask & (fold == k)
        if kind == "gbm":
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               l2_regularization=1.0, random_state=0)
        else:
            m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=3, scoring="neg_log_loss", max_iter=2000)
        m.fit(X[tr], target[tr])
        p = m.predict_proba(X[te])
        out[te] = p if n_class > 1 else p[:, [1]]
    return out


def ece(pred, actual, bins=10):
    """mean |predicted - observed| over equal-count bins (weighted)."""
    df = pd.DataFrame({"p": pred, "a": actual})
    df["b"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    t = df.groupby("b").agg(p=("p", "mean"), a=("a", "mean"))
    return float((t.p - t.a).abs().mean())


rows, curves = [], {}
for name, (X, kind) in variants.items():
    s = crossfit(X, pattern, obs, y, kind, 3)            # evaluated on every true fact
    s10, s01, s11 = s[:, 0], s[:, 1], s[:, 2]
    pi = np.maximum(s11 / (s11 + s10 * s01), crc.PI_MIN)
    # (1) pattern-model calibration on the observed items (needs no labels)
    cal_s = {c: ece(s[obs, i], (pattern[obs] == i).astype(float)) for i, c in enumerate(["s10", "s01", "s11"])}
    # oracle pi with the same Z (uses labels) - is Z enough to predict capture?
    po = np.maximum(crossfit(X, obs.astype(int), y, y, "logit", 1)[:, 0], crc.PI_MIN)
    hit = g & obs
    rows.append({
        "variant": name,
        "ECE s10/s01/s11 (observed)": "/".join(f"{cal_s[c]:.3f}" for c in cal_s),
        "mean pi-hat (true facts)": float(pi[y].mean()), "actual": float(obs[y].mean()),
        "ECE pi-hat vs truth": ece(pi[y], obs[y].astype(float)),
        "ECE oracle pi vs truth": ece(po[y], obs[y].astype(float)),
        "n00 g-TP est": float((1 / pi[hit] - 1).sum()), "n00 g-TP actual": int((g & y & ~obs).sum()),
        "precision CRC": 100 * (1 / pi[hit]).sum() / D, "precision oracle": 100 * (1 / po[hit]).sum() / D,
        "share pi-hat<0.1 among hits": float((pi[hit] < 0.1).mean()), "truth": truth})
    df = pd.DataFrame({"p": pi[y], "a": obs[y]})
    df["b"] = pd.qcut(df.p.rank(method="first"), 10, labels=False)
    curves[name] = df.groupby("b").agg(p=("p", "mean"), a=("a", "mean"))
    print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))

# figure: calibration of pi-hat for each variant
plt.rcParams.update({"font.family": ["PingFang SC", "Arial Unicode MS"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#b9b8b2"
COLS = ["#2a78d6", "#eb6834", "#1baf7a"]
fig, ax = plt.subplots(figsize=(7.2, 6), facecolor=SURF)
ax.set_facecolor(SURF)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color(GRID)
ax.tick_params(colors=INK2, length=0)
ax.plot([0, 1], [0, 1], color=REF, lw=1, label="y = x (exact)")
show = ["base Z + logistic regression", "Z + Llama + rule list nominated", "Z + all other lists nominated"]
for col, name in zip(COLS, show):
    c = curves[name]
    prec = {r["variant"]: r["precision CRC"] for r in rows}[name]
    ax.plot(c.p, c.a, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=f"{name} (precision {prec:.1f}%)")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel(r"CRC $\hat{\pi}$ (decile means)", color=INK2)
ax.set_ylabel("share captured by at least one list", color=INK2)
ZH = {"qtext": "Qwen intro-only", "qmem": "Qwen memory-only", "qwen": "Qwen", "llama": "Llama"}
ax.set_title(f"{ZH.get(A, A)} + {ZH.get(B, B)}: calibration of π after adding fact-level Z (true precision {truth:.1f}%)",
             loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="upper left", labelcolor=INK2)
fig.tight_layout()
fig.savefig(f"{OUT}.png", dpi=150, facecolor=SURF)
