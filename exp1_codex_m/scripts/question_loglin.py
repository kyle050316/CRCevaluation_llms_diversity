"""Design B on CoDEx-M with more lists at question level: the seven source lists (six LLM lists and the rule list)
each cover a question (h, r) if they hold a verified true fact of it. Within strata of the main model's best score
margin on the question, a Poisson log-linear model on the 2^7 - 1 observed capture patterns (main effects, or main
effects plus all two-way interactions) predicts the number of questions no list covers. Then
    Pred_hat = sum over strata of [ Pred on covered questions + n0_hat * mean |g_q| over covered questions ],
    precision = TP_hat / Pred_hat with TP_hat the fact-level CRC-IPW (enriched Z, two merged lists, unchanged).
Two-list Chapman within the same strata is the reference. Point estimates only.

usage: python -I question_loglin.py PKL KGE_DIR FULL_NPZ [N_STRATA]
"""
import glob
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import zfeat  # noqa: E402

PKL, KGE, FULL = sys.argv[1:4]
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
y = items.label.values.astype(float)
LISTS = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem", "struct"]
Rk = items[[f"R_{n}" for n in LISTS]].values.astype(float)


def best_threshold(s, lab):
    o = np.argsort(s)
    s, lab = s[o], lab[o]
    cand = np.concatenate([[s[0] - 1], (s[1:] + s[:-1]) / 2, [s[-1] + 1]])
    acc = (lab.sum() - np.concatenate([[0], np.cumsum(lab)])) + np.concatenate([[0], np.cumsum(1 - lab)])
    return cand[int(np.argmax(acc))]


models = {"ComplEx-ssl (g)": items.g.values.astype(float)}
for f in sorted(glob.glob(f"{KGE}/*_pool_scores.csv")):
    name = os.path.basename(f).replace("_pool_scores.csv", "")
    sc = pd.read_csv(f, dtype={"h": str, "r": str, "t": str})
    va, te = sc[sc.split == "valid"], sc[sc.split == "test"]
    glob_thr = best_threshold(va.score.values, va.label.values.astype(float))
    thr = {r: best_threshold(g_.score.values, g_.label.values.astype(float)) for r, g_ in va.groupby("r")}
    te = te.assign(pred=(te.score.values >= te.r.map(thr).fillna(glob_thr).values).astype(float))
    m = items[["h", "r", "t", "label"]].merge(te[["h", "r", "t", "label", "pred"]], how="left",
                                              on=["h", "r", "t", "label"], validate="one_to_one")
    models[name] = m.pred.fillna(0).values
names = list(models)
G = np.column_stack([models[k] for k in names])
zf = np.load(FULL)
W = np.nan_to_num(zf["ipw_new"][0].astype(float))
TP_hat = W @ G[zf["obs_index"]]
TP_true = G.T @ y

key = (items.h + "|" + items.r).values
uq, qcode = np.unique(key, return_inverse=True)
Qn = len(uq)
cap = np.zeros((Qn, len(LISTS)))
np.add.at(cap, qcode, Rk)
cap = (cap > 0).astype(int)
cov = cap.any(1)
ans = np.bincount(qcode, weights=y, minlength=Qn) > 0          # question has a true answer (uses the truth)
Gq = np.zeros((Qn, G.shape[1]))
np.add.at(Gq, qcode, G)
TPq = np.zeros((Qn, G.shape[1]))
np.add.at(TPq, qcode, G * y[:, None])
gmax = pd.Series((items.s_fwd - items.thr_s_fwd).values).groupby(qcode).max().values
strata = pd.qcut(gmax, NS, labels=False, duplicates="drop")

PATS = np.array([p for p in itertools.product([0, 1], repeat=len(LISTS)) if any(p)])
PAIRS = list(itertools.combinations(range(len(LISTS)), 2))


def design(P, two_way):
    cols = [P]
    if two_way:
        cols.append(np.column_stack([P[:, a] * P[:, b] for a, b in PAIRS]))
    return np.column_stack(cols).astype(float)


def n0_loglin(capm, two_way):
    idx = {tuple(p): i for i, p in enumerate(PATS)}
    cnt = np.zeros(len(PATS))
    for row in capm:
        cnt[idx[tuple(row)]] += 1
    m = PoissonRegressor(alpha=1e-4, max_iter=5000).fit(design(PATS, two_way), cnt)
    return float(np.exp(m.intercept_))


def n0_chapman(capm):
    a = capm[:, :6].any(1)
    b = capm[:, 6].astype(bool)
    n1, n2, n11 = a.sum(), b.sum(), (a & b).sum()
    return float((n1 + 1) * (n2 + 1) / (n11 + 1) - 1 - (a | b).sum())


rows = []
for s in np.unique(strata):
    k = strata == s
    kc = k & cov
    capm = cap[kc]
    rows.append(dict(stratum=int(s), Q=int(k.sum()), covered=int(kc.sum()), missed_true=int((k & ~cov).sum()),
                     missed_ans=int((k & ~cov & ans).sum()),
                     n0_chapman2=n0_chapman(capm), n0_indep7=n0_loglin(capm, False),
                     n0_2way7=n0_loglin(capm, True), gq_cov=Gq[kc].mean(0), gq_unc=Gq[k & ~cov].mean(0)))
S = pd.DataFrame(rows)
print(S[["stratum", "Q", "covered", "missed_true", "missed_ans", "n0_chapman2", "n0_indep7", "n0_2way7"]]
      .round(0).to_string(index=False))
print("totals: missed (true)", int(S.missed_true.sum()), "of which answerable", int(S.missed_ans.sum()),
      {c: round(S[c].sum()) for c in ["n0_chapman2", "n0_indep7", "n0_2way7"]})

pred_all = Gq.sum(0)
pred_B = Gq[cov].sum(0)
out_ans_unc = Gq[~cov & ans].sum(0)          # g's outputs on answerable questions no list covers
out_unans = Gq[~ans].sum(0)                  # g's outputs on questions without a true answer (all false)
TP_B = TPq[cov].sum(0)
out = pd.DataFrame({"model": names, "truth_all": 100 * TP_true / pred_all, "truth_cov": 100 * TP_B / pred_B,
                    "naive_cov": 100 * (G[:, :] * (Rk.any(1) & (y > 0))[:, None]).sum(0) / pred_B,
                    "est_B_naive": 100 * TP_hat / pred_B, "out_B": pred_B, "out_ans_unc": out_ans_unc,
                    "out_unans": out_unans})
for c in ["n0_chapman2", "n0_2way7"]:
    extra = sum(r[c] * r["gq_cov"] for _, r in S.iterrows())
    out[f"extra_{c}"] = extra
    out[c] = 100 * TP_hat / (pred_B + extra)
    out[f"{c}+unans"] = 100 * TP_hat / (pred_B + extra + out_unans)
extra_or = sum(r["missed_ans"] * r["gq_cov"] for _, r in S.iterrows())
out["oracle_ans+unans"] = 100 * TP_hat / (pred_B + extra_or + out_unans)
pd.set_option("display.width", 250)
print(out.round(1).to_string(index=False))
print(f"TP_hat / TP: {np.round(TP_hat / TP_true, 3).tolist()}")
for c in ["est_B_naive", "naive_cov", "n0_chapman2", "n0_2way7", "n0_chapman2+unans", "n0_2way7+unans", "oracle_ans+unans"]:
    print(f"{c}: MAE vs truth_all {(out[c] - out.truth_all).abs().mean():.2f}, vs truth_cov "
          f"{(out[c] - out.truth_cov).abs().mean():.2f}")
