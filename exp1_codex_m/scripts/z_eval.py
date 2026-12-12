"""Add label-free information to Z, one group at a time, and measure how well CRC's pi-hat matches the truth.

Every feature is available before any label is revealed:
  g      : g's own score and margin (ComplEx)
  pop    : Wikidata sitelink counts of head and tail (public metadata)
  rule   : rule-mining score of the candidate (training graph only)
  lists  : the OTHER lists' raw output: nominated or not, rank in the list, list length for the query
  llama / qwen : LLM confidence for the candidate (log-prob of answering its name; Yes/No judgement logit)
The two lists being evaluated never contribute features (that would make pi(Z) degenerate).

usage: python -I z_eval.py LINKED_PKL POP_JSON SCORE_DIR OUT_PREFIX A B
"""
import json
import os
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

PKL, POP, SCORES, OUT, A, B = sys.argv[1:7]
items = pd.read_pickle(PKL).reset_index(drop=True)
LLM = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem"]
for c in ["R", "W"]:
    items[f"{c}_llmall"] = items[[f"{c}_{n}" for n in LLM]].max(axis=1)
y, g = items.label.values == 1, items.g.values == 1
R1, R2 = items[f"R_{A}"].values == 1, items[f"R_{B}"].values == 1
obs = R1 | R2
pattern = np.where(R1 & R2, 2, np.where(R1, 0, 1))
heads = items.h.values
D = int(g.sum())
truth = 100 * (g & y).sum() / D
used = {A, B} | (set(LLM) if "llmall" in (A, B) else set())


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1)


groups = {}
groups["g"] = np.column_stack([z(items.s_fwd), z(items.g_score)])
if os.path.exists(POP):
    pop = json.load(open(POP))
    f = lambda ids, k: np.log1p([pop.get(i, {}).get(k, 0) for i in ids])  # noqa: E731
    groups["pop"] = np.column_stack([z(f(items.h, "n_wiki")), z(f(items.t, "n_wiki")),
                                     z(f(items.h, "n_sitelinks")), z(f(items.t, "n_sitelinks"))])
if "struct" not in used:
    groups["rule"] = np.column_stack([z(items.S_struct), (items.S_struct > 0).astype(float)])
others = [n for n in LLM + ["struct"] if n not in used]
cols = []
for n in others:
    nom = ((items[f"R_{n}"] + items[f"W_{n}"]) > 0).astype(float).values
    cols.append(nom)
    if f"RK_{n}" in items:
        rk = items[f"RK_{n}"].values
        cols += [np.where(rk > 0, 1 / np.maximum(rk, 1), 0), z(np.log1p(items[f"NL_{n}"].values))]
if cols:
    groups["lists"] = np.column_stack(cols)
for m in ["llama", "qwen"]:
    p = f"{SCORES}/{m}_scores.jsonl"
    if os.path.exists(p):
        sc = pd.read_json(p, lines=True).set_index("i").loc[np.arange(len(items))]
        jl = (sc.j_lp_yes - sc.j_lp_no).clip(-20, 20)
        groups[m] = np.column_stack([z(sc.qa_mean), z(sc.qa_sum), z(sc.qa_first), z(sc.qa_end), z(jl)])

X0 = crc.design(items)
order = [k for k in ["g", "pop", "rule", "lists", "llama", "qwen"] if k in groups]
NAMES = {"g": "g score", "pop": "entity popularity", "rule": "rule score", "lists": "outputs of other lists",
         "llama": "Llama confidence", "qwen": "Qwen confidence"}
variants = [("base Z", X0, "logit")]
acc = [X0]
for k in order:
    acc.append(groups[k])
    variants.append(("+ " + NAMES[k], np.column_stack(acc), "logit"))
if any(k in groups for k in ["llama", "qwen"]):
    llm_only = [X0] + [groups[k] for k in ["llama", "qwen"] if k in groups]
    variants.append(("base Z + LLM confidence only", np.column_stack(llm_only), "logit"))
variants.append(("all (gradient boosting)", np.column_stack(acc), "gbm"))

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
            m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=3, scoring="neg_log_loss", max_iter=3000)
        m.fit(X[tr], target[tr])
        p = m.predict_proba(X[te])
        out[te] = p if n_class > 1 else p[:, [1]]
    return out


def ece(pred, actual, bins=10):
    df = pd.DataFrame({"p": pred, "a": actual})
    df["b"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    t = df.groupby("b").agg(p=("p", "mean"), a=("a", "mean"))
    return float((t.p - t.a).abs().mean()), t


rows, curves = [], {}
hit = g & obs
for name, X, kind in variants:
    s = crossfit(X, pattern, obs, y, kind, 3)
    s10, s01, s11 = s[:, 0], s[:, 1], s[:, 2]
    pi = np.maximum(s11 / (s11 + s10 * s01), crc.PI_MIN)
    st = crossfit(X, pattern, obs & g, y & g, kind, 3)          # target-specific (fit on g's hits)
    pi_t = np.maximum(st[:, 2] / (st[:, 2] + st[:, 0] * st[:, 1]), crc.PI_MIN)
    e_pat = np.mean([ece(s[obs, i], (pattern[obs] == i).astype(float))[0] for i in range(3)])
    e_pi, curve = ece(pi[y], obs[y].astype(float))
    curves[name] = curve
    rows.append({"Z": name, "n_features": X.shape[1], "pattern-model ECE (no labels)": e_pat,
                 "pi ECE vs truth": e_pi, "mean pi-hat": float(pi[y].mean()), "actual": float(obs[y].mean()),
                 "n00 gTP est": float((1 / pi[hit] - 1).sum()), "n00 gTP actual": int((g & y & ~obs).sum()),
                 "precision shared": 100 * (1 / pi[hit]).sum() / D,
                 "precision target": 100 * (1 / pi_t[hit]).sum() / D,
                 "share pi<0.1 (hits)": float((pi[hit] < 0.1).mean()), "truth": truth})
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.family": ["PingFang SC", "Arial Unicode MS"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#b9b8b2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.15]})
for ax in axes:
    ax.set_facecolor(SURF)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
ax = axes[0]
ax.plot([0, 1], [0, 1], color=REF, lw=1, label="y = x (exact)")
best = res.iloc[1:].sort_values("pi ECE vs truth").Z.iloc[0]
mid = variants[len(order) - 1][0] if len(order) > 1 else best
for col, nm in zip([BLUE, ORANGE, AQUA], dict.fromkeys(["base Z", mid, best])):
    c = curves[nm]
    pr = res.set_index("Z").loc[nm, "precision shared"]
    ax.plot(c.p, c.a, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=f"{nm} (precision {pr:.1f}%)")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel(r"CRC $\hat{\pi}$ (decile means)", color=INK2)
ax.set_ylabel("share captured by at least one list", color=INK2)
ax.set_title(r"(a) Calibration of $\hat{\pi}$", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper left", labelcolor=INK2, fontsize=9)
ax = axes[1]
yy = np.arange(len(res))[::-1]
ax.barh(yy, res["precision shared"], height=0.55, color=BLUE, edgecolor=SURF, linewidth=2, label="shared fit")
ax.scatter(res["precision target"], yy, color=ORANGE, s=64, edgecolor=SURF, linewidth=2, zorder=3,
           label="g-specific fit")
for v, vt, t_ in zip(res["precision shared"], res["precision target"], yy):
    ax.text(max(v, vt) + 1.5, t_, f"{v:.1f}", color=INK, fontsize=9, va="center")
ax.axvline(truth, color=INK2, lw=1)
ax.text(truth, len(res) - 0.35, f"truth {truth:.1f}%", color=INK2, fontsize=9, ha="center")
ax.set_yticks(yy, res.Z, color=INK)
ax.set_xlim(0, 105)
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("estimated precision (%)", color=INK2)
ax.set_title("(b) Precision as Z grows (cumulative, top to bottom)", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, labelcolor=INK2)
ZH = {"qtext": "Qwen intro-only", "qmem": "Qwen memory-only", "qwen": "Qwen", "llama": "Llama", "llmall": "merged LLM",
      "struct": "rule list"}
fig.suptitle(f"Lists: {ZH.get(A, A)} + {ZH.get(B, B)}", x=0.01, ha="left", color=INK, fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}.png", dpi=150, facecolor=SURF)
