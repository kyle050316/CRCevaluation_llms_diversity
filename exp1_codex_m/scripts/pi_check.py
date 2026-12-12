"""Is pi-hat right?  Capture-pattern counts (11 / 10 / 01 / 00) and calibration of pi-hat against the hidden labels.

usage: python -I pi_check.py RAW_DIR LINKED_PKL LIST_A LIST_B OUT_PREFIX LABEL_A LABEL_B
LIST may be 'llmall' (= captured by any of the six LLM lists).  Writes OUT_PREFIX.json and OUT_PREFIX.png.

pi(Z) = P(a true fact is captured by at least one list | Z).
  CRC pi-hat : from the three-class pattern model on observed items, pi = q12 / (q1 q2) (needs Assumption 2)
  oracle pi  : logistic regression of "captured" on Z over ALL true facts (needs the hidden labels)
Both are cross-fitted (5 folds by head entity) and evaluated on every true fact, including the 00 ones.
"""
import json
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

RAW, PKL, A, B, OUT, LA, LB = sys.argv[1:8]
items = pd.read_pickle(PKL).reset_index(drop=True)
LLM = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem"]
items["R_llmall"] = items[[f"R_{n}" for n in LLM]].max(axis=1)
rels = json.load(open(f"{RAW}/codex_repo/data/relations/en/relations.json"))
X = crc.design(items)
y, g = items.label.values == 1, items.g.values == 1
R1, R2 = items[f"R_{A}"].values == 1, items[f"R_{B}"].values == 1
obs = R1 | R2
pattern = np.where(R1 & R2, 2, np.where(R1, 0, 1))
groups = items.h.values


def counts(m):
    return dict(n11=int((m & R1 & R2).sum()), n10=int((m & R1 & ~R2).sum()),
                n01=int((m & ~R1 & R2).sum()), n00=int((m & ~R1 & ~R2).sum()))


res = {"pair": f"{A}+{B}", "all_true": counts(y), "g_true_pos": counts(y & g)}

# CRC pi-hat for every true fact (shared nuisance, fitted on all observed items)
s = crc.crossfit_q(X, pattern, groups, obs, y, 5, C="cv", seed=0)
q1, q2, q12, pi = crc.q_from_s(s)
pi_c = np.maximum(pi, crc.PI_MIN)
# target-specific pi-hat (fitted on observed items that g predicts true)
s_t = crc.crossfit_q(X, pattern, groups, obs & g, y & g, 5, C="cv", seed=0)
pi_t = np.maximum(crc.q_from_s(s_t)[3], crc.PI_MIN)

# oracle pi: P(captured | Z) on all true facts, cross-fitted with the same folds
uniq = np.unique(groups)
fold_of = dict(zip(uniq, np.random.default_rng(0).integers(0, 5, len(uniq))))
fold = np.array([fold_of[x] for x in groups])
pi_or = np.full(len(items), np.nan)
for k in range(5):
    tr, te = y & (fold != k), y & (fold == k)
    m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=3, scoring="neg_log_loss", max_iter=2000)
    m.fit(X[tr], obs[tr].astype(int))
    pi_or[te] = m.predict_proba(X[te])[:, 1]
pi_orc = np.maximum(pi_or, crc.PI_MIN)


def n00_hat(mask, p):
    return float((1 / p[mask & obs] - 1).sum())


c, cg = res["all_true"], res["g_true_pos"]
res["n00_est_all"] = dict(actual=c["n00"], oracle=n00_hat(y, pi_orc), crc=n00_hat(y, pi_c),
                          lincoln_petersen=c["n10"] * c["n01"] / c["n11"])
res["n00_est_gTP"] = dict(actual=cg["n00"], oracle=n00_hat(y & g, pi_orc), crc_shared=n00_hat(y & g, pi_c),
                          crc_target=n00_hat(y & g, pi_t), lincoln_petersen=cg["n10"] * cg["n01"] / cg["n11"])
D = int(g.sum())
res["precision"] = {k: 100 * (int((y & g & obs).sum()) + v) / D for k, v in res["n00_est_gTP"].items()}
res["mean_over_true"] = dict(
    pi_actual=float(obs[y].mean()), pi_crc=float(pi_c[y].mean()), pi_oracle=float(pi_orc[y].mean()),
    p1_actual=float(R1[y].mean()), p1_crc=float((pi * q1)[y].mean()),
    p2_actual=float(R2[y].mean()), p2_crc=float((pi * q2)[y].mean()))
res["mean_over_observed"] = dict(pi_crc=float(pi_c[obs].mean()), pi_oracle=float(pi_orc[obs].mean()))

# calibration: true facts binned by predicted pi, actual share captured in each bin
cal = {}
for name, p in [("crc", pi_c), ("oracle", pi_orc)]:
    df = pd.DataFrame({"p": p[y], "c": obs[y]})
    df["bin"] = pd.qcut(df.p.rank(method="first"), 10, labels=False)
    cal[name] = df.groupby("bin").agg(pred=("p", "mean"), actual=("c", "mean"), n=("c", "size")).reset_index()
res["calibration"] = {k: v.round(4).to_dict("records") for k, v in cal.items()}
per = pd.DataFrame({"r": items.r.values[y], "p": pi_c[y], "c": obs[y]}).groupby("r").agg(
    pred=("p", "mean"), actual=("c", "mean"), K=("c", "size"))
per = per[per.K >= 80].assign(label=lambda d: [rels[r]["label"] for r in d.index])
res["per_relation"] = per.round(4).to_dict("index")
json.dump(res, open(f"{OUT}.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.family": ["PingFang SC", "Arial Unicode MS"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, REF = "#2a78d6", "#eb6834", "#b9b8b2"
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=SURF,
                         gridspec_kw={"width_ratios": [1.25, 1, 1]})
for ax in axes:
    ax.set_facecolor(SURF)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)

# (a) pattern counts among all true facts
ax = axes[0]
e = res["n00_est_all"]
rows = [(f"11  captured by both", c["n11"], BLUE), (f"10  only {LA}", c["n10"], BLUE), (f"01  only {LB}", c["n01"], BLUE),
       ("00  actual (needs labels)", c["n00"], BLUE),
       ("00  estimate: CRC $\\hat{\\pi}$ (list overlap + Z)", e["crc"], ORANGE),
       ("00  estimate: Lincoln-Petersen (no Z)", e["lincoln_petersen"], ORANGE),
       ("00  reference: oracle π (fit with labels)", e["oracle"], REF)]
ypos = np.arange(len(rows))[::-1]
ax.barh(ypos, [r[1] for r in rows], height=0.55, color=[r[2] for r in rows], edgecolor=SURF, linewidth=2)
for yy, (lab, v, _) in zip(ypos, rows):
    ax.text(v + 60, yy, f"{v:,.0f}", va="center", ha="left", color=INK, fontsize=10)
ax.set_yticks(ypos, [r[0] for r in rows], color=INK)
ax.axhline(3.5 - 0.0, color=GRID, lw=1)
ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_xlabel("number of true facts", color=INK2)
ax.set_title(f"(a) Capture patterns of true facts (K = {sum(c.values()):,})", loc="left", color=INK, fontsize=12)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="actual (labels)"), Patch(color=ORANGE, label="CRC estimate"),
                   Patch(color=REF, label="oracle reference")], frameon=False, loc="upper right", labelcolor=INK2)

# (b) calibration of pi
ax = axes[1]
ax.plot([0, 1], [0, 1], color=REF, lw=1, zorder=1, label="y = x (exact)")
for name, col, lab in [("oracle", MUTED, "oracle π (fit with labels)"), ("crc", ORANGE, "CRC $\\hat{\\pi}$ (list overlap)")]:
    d = cal[name]
    ax.plot(d.pred, d.actual, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, zorder=3, label=lab)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("predicted capture probability π (decile means)", color=INK2)
ax.set_ylabel("share captured by at least one list", color=INK2)
ax.set_title("(b) Calibration of π, by decile", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper left", labelcolor=INK2)
ax.add_artist(ax.get_legend())

# (c) per relation
ax = axes[2]
ax.plot([0, 1], [0, 1], color=REF, lw=1, zorder=1)
ax.scatter(per.pred, per.actual, s=per.K / per.K.max() * 600 + 30, color=ORANGE, alpha=0.85,
           edgecolor=SURF, linewidth=2, zorder=3)
ZH = {"P106": "occupation", "P27": "citizenship", "P1412": "language", "P136": "genre", "P463": "member of", "P69": "educated at"}
for r_, row in per.sort_values("K", ascending=False).head(6).iterrows():
    right = row.pred > 0.9 or r_ == "P136"
    ax.annotate(f"{ZH.get(r_, row.label)} ({row.K:,})", (row.pred, row.actual),
                xytext={"P1412": (-10, 9), "P27": (-10, -9)}.get(r_, (-10, -4) if right else (10, -4)),
                textcoords="offset points",
                ha="right" if right else "left", va="center", color=INK2, fontsize=9,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=1, alpha=0.85), zorder=4)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("true facts in the relation: mean CRC $\\hat{\\pi}$", color=INK2)
ax.set_ylabel("true facts in the relation: share captured", color=INK2)
ax.set_title("(c) By relation: larger dot = more true facts", loc="left", color=INK, fontsize=12)
fig.suptitle(f"List 1 = {LA}, list 2 = {LB}: is the CRC $\\hat{{\\pi}}$ accurate?", x=0.01, ha="left", color=INK, fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}.png", dpi=150, facecolor=SURF)

print(json.dumps({k: res[k] for k in ["all_true", "g_true_pos", "n00_est_all", "n00_est_gTP", "precision",
                                      "mean_over_true", "mean_over_observed"]}, indent=1, default=float))
print("calibration (crc):\n", cal["crc"].round(3).to_string(index=False))
print("per relation:\n", per.sort_values("K", ascending=False).round(3).to_string())
