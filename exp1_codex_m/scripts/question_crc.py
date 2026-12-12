"""Design B on CoDEx-M: g is asked only the questions that a list covers, and the precision denominator is
extrapolated to the other questions with a question-level two-list CRC.

A question q is a query (h, r) ("hr") or a head entity ("h"). List j covers q if it holds at least one verified
true fact of q. Among covered questions the capture pattern (1,0), (0,1), (1,1) is regressed on question-level
covariates Z_q (multinomial logistic regression, cross-fitted over head entities, as in crc.py), and
rho(Z_q) = s11 / (s11 + s10 s01) is the probability that q is covered. Then
    Pred_hat = sum over covered q of |g_q| / rho_hat(Z_q),
    TP_hat   = fact-level CRC-IPW with the enriched Z (weights from boot_fit.py, unchanged),
    precision (design B, corrected) = TP_hat / Pred_hat.
Reference values: the precision estimate when every question is asked (TP_hat / Pred), the uncorrected design-B
estimate TP_hat / Pred_B (Pred_B = outputs on covered questions), and the truths on all and on covered questions.

Question-level Z_q uses no truth and no list output:
  ent   relation (hr only), head type, log degree of h, log training facts with the same (h, r) (hr only),
        length of h's Wikipedia introduction, Wikidata popularity of h
  ent+g ent plus the main model's best score margin over the question's candidates

Intervals: the head-entity bootstrap of boot_fit.py (fact-level weights refitted per replicate); rho is refitted
on the same replicate.

usage: python -I question_crc.py PKL POP KGE_DIR FULL_NPZ N_BOOT OUT_JSON [JOBS]
"""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402
import zfeat  # noqa: E402

PKL, POP, KGE, FULL, NB, OUT = sys.argv[1:7]
NB = int(NB)
JOBS = int(sys.argv[7]) if len(sys.argv) > 7 else 8
items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
y = items.label.values.astype(float)
R1, R2 = items["R_llmall"].values.astype(float), items["R_struct"].values.astype(float)
obs = (R1 + R2) > 0


# ---------------------------------------------------------------- the eight models (as eval_ab.py)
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
G = np.column_stack([models[k] for k in names])            # items x models

# ---------------------------------------------------------------- fact-level CRC-IPW weights (enriched Z)
zf = np.load(FULL)
oi = zf["obs_index"]
assert np.array_equal(oi, np.flatnonzero(obs))
head_codes = zf["head_codes"]
mult_head = zf["mult_head"][: NB + 1].astype(np.int64)
W_fact = np.nan_to_num(zf["ipw_new"][: NB + 1].astype(float)) * zf["m"][: NB + 1]   # reps x observed items
TP_hat = W_fact @ G[oi]                                                              # reps x models
N_hat = W_fact.sum(1)                                                                # reps
TP_true = G.T @ y
N_true = y.sum()

# ---------------------------------------------------------------- question-level covariates
pop = json.load(open(POP))
lp = lambda k: np.log1p([pop.get(h, {}).get(k, 0) for h in items.h])  # noqa: E731
items["pop_wiki_h"], items["pop_site_h"] = lp("n_wiki"), lp("n_sitelinks")
items["g_margin"] = items.s_fwd - items.thr_s_fwd


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1)


def question_table(unit):
    key = items.h if unit == "h" else items.h + "|" + items.r
    uq, qcode = np.unique(key.values, return_inverse=True)
    Qn = len(uq)
    first = pd.Series(np.arange(len(items))).groupby(qcode).first().values     # one item per question
    A = np.bincount(qcode, weights=R1, minlength=Qn) > 0
    B = np.bincount(qcode, weights=R2, minlength=Qn) > 0
    Gq = np.zeros((Qn, G.shape[1]))
    np.add.at(Gq, qcode, G)
    TPq = np.zeros((Qn, G.shape[1]))
    np.add.at(TPq, qcode, G * y[:, None])
    f = items.iloc[first].reset_index(drop=True)
    keep = f.type_h.value_counts().index[:20]
    parts = [pd.get_dummies(f.type_h.where(f.type_h.isin(keep), "other"), prefix="th", dtype=float)]
    if unit == "hr":
        parts.append(pd.get_dummies(f.r, prefix="r", dtype=float))
        num = ["deg_h", "fan_hr", "len_ext_h", "pop_wiki_h", "pop_site_h"]
    else:
        num = ["deg_h", "len_ext_h", "pop_wiki_h", "pop_site_h"]
    parts.append(pd.DataFrame({c: zscore(f[c]) for c in num}))
    X_ent = pd.concat(parts, axis=1).values
    gmax = pd.Series(items.g_margin.values).groupby(qcode).max().values
    X_g = np.column_stack([X_ent, zscore(gmax), (gmax > 0).astype(float)])
    return dict(Qn=Qn, A=A, B=B, cov=A | B, pat=np.where(A & B, 2, np.where(A, 0, 1)), hq=head_codes[first],
                Gq=Gq, TPq=TPq, X={"ent": X_ent, "ent+g": X_g})


def rho_fit(X, pat, hq, cov, mult, C, seed):
    """Cross-fitted rho on covered questions of one (re)sample; mult = multiplicity of each question."""
    idx = np.repeat(np.flatnonzero(cov), mult[cov])
    s = crc.crossfit_q(X[idx], pat[idx], hq[idx], np.ones(len(idx), bool), np.ones(len(idx), bool), 5, C=C,
                       seed=seed)
    rho = np.full(len(pat), np.nan)
    rho[idx] = np.maximum(crc.q_from_s(s)[3], crc.PI_MIN)          # copies of a question share a fold
    return rho


def oracle_cover_prob(X, cov, hq, seed=0):
    """P(q covered | Z_q) fitted on ALL questions (uses the truth: which questions exist), cross-fitted by head.
    Separates list dependence (which CRC cannot see) from what Z_q cannot explain."""
    folds = np.random.default_rng(seed).integers(0, 5, hq.max() + 1)[hq]
    p = np.zeros(len(cov))
    for k in range(5):
        tr, te = folds != k, folds == k
        p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], cov[tr]).predict_proba(X[te])[:, 1]
    return np.maximum(p, crc.PI_MIN)


def odds_ratio_on_all(X, A, B):
    """Question-level conditional odds ratio of A and B given Z_q over all questions (uses the truth)."""
    m = LogisticRegression(C=1.0, max_iter=3000).fit(np.column_stack([A.astype(float), X]), B.astype(float))
    return float(np.exp(m.coef_[0][0]))


def one_rep(b, Q, X, C):
    mult = mult_head[b][Q["hq"]]
    rho = rho_fit(X, Q["pat"], Q["hq"], Q["cov"], mult, C, seed=b)
    cov = Q["cov"] & (mult > 0)
    inv = np.where(cov, mult / np.nan_to_num(rho, nan=1.0), 0.0)
    pred_hat = inv @ Q["Gq"]
    pred_B = (mult * cov) @ Q["Gq"]
    pred_all = mult @ Q["Gq"]
    return dict(pred_hat=pred_hat, pred_B=pred_B, pred_all=pred_all, Q_hat=float(inv.sum()),
                Q_cov=float((mult * cov).sum()), Q_all=float(mult.sum()), rho_cov=np.nan_to_num(rho[cov]))


res = {"models": names, "units": {}}
for unit in ["hr", "h"]:
    Q = question_table(unit)
    TP_B = Q["TPq"][Q["cov"]].sum(0)
    pred_B0 = Q["Gq"][Q["cov"]].sum(0)
    pred_all0 = Q["Gq"].sum(0)
    ures = {"n_questions": Q["Qn"], "n_covered": int(Q["cov"].sum()),
            "patterns_covered": np.bincount(Q["pat"][Q["cov"]], minlength=3).tolist()}
    for zname, X in Q["X"].items():
        ures[f"OR_{zname}"] = odds_ratio_on_all(X, Q["A"], Q["B"])
        p_or = oracle_cover_prob(X, Q["cov"], Q["hq"])
        pred_or = (Q["cov"] / p_or) @ Q["Gq"]
        ures[f"oracle_{zname}"] = dict(Q_hat=float((Q["cov"] / p_or).sum()),
                                       prec=(100 * TP_hat[0] / pred_or).tolist(),
                                       prec_trueTP=(100 * TP_true / pred_or).tolist())
        for C in [1.0, "cv"] if zname == "ent" else [1.0]:
            reps = Parallel(n_jobs=JOBS)(delayed(one_rep)(b, Q, X, C) for b in range(NB + 1 if C == 1.0 else 1))
            P = np.array([r["pred_hat"] for r in reps])
            prec_corr = 100 * TP_hat[: len(reps)] / P
            prec_A = 100 * TP_hat[: len(reps)] / np.array([r["pred_all"] for r in reps])
            prec_Bn = 100 * TP_hat[: len(reps)] / np.array([r["pred_B"] for r in reps])
            rows = []
            for j, mdl in enumerate(names):
                row = dict(model=mdl, truth_all=100 * TP_true[j] / pred_all0[j], truth_cov=100 * TP_B[j] / pred_B0[j],
                           est_A=prec_A[0, j], est_B_naive=prec_Bn[0, j], est_B_corr=prec_corr[0, j],
                           pred_all=pred_all0[j], pred_B=pred_B0[j], pred_hat=P[0, j],
                           recall_truth_all=100 * TP_true[j] / N_true, recall_truth_B=100 * TP_B[j] / N_true,
                           recall_est=100 * TP_hat[0, j] / N_hat[0])
                if len(reps) > 1:
                    for k, arr in [("A", prec_A), ("B_corr", prec_corr)]:
                        lo, hi = np.percentile(arr[1:, j], [2.5, 97.5])
                        row[f"ci_{k}"] = [float(lo), float(hi)]
                        row[f"cover_{k}"] = bool(lo <= row["truth_all"] <= hi)
                rows.append({k: (float(v) if isinstance(v, (np.floating, float, np.integer)) else v)
                             for k, v in row.items()})
            r0 = reps[0]
            ures[f"{zname}|C={C}"] = dict(Q_hat=r0["Q_hat"], rho_mean_cov=float(r0["rho_cov"].mean()),
                                         share_rho_floor=float((r0["rho_cov"] <= crc.PI_MIN + 1e-12).mean()),
                                         rows=rows)
            df = pd.DataFrame(rows)
            print(f"\n[{unit}] Z_q={zname} C={C}: questions {Q['Qn']}, covered {int(Q['cov'].sum())}, "
                  f"Q_hat {r0['Q_hat']:.0f}, OR|Z_q {ures[f'OR_{zname}']:.2f}, mean rho on covered "
                  f"{r0['rho_cov'].mean():.3f}", flush=True)
            cols = ["model", "truth_all", "truth_cov", "est_A", "est_B_naive", "est_B_corr", "pred_all", "pred_B",
                    "pred_hat"] + [c for c in ["cover_A", "cover_B_corr"] if c in df]
            print(df[cols].round(1).to_string(index=False), flush=True)
            err = df.est_B_corr - df.truth_all
            orc = ures[f"oracle_{zname}"]
            print(f"  oracle cover prob (uses truth): Q_hat {orc['Q_hat']:.0f}, precision "
                  f"{np.round(orc['prec'], 1).tolist()}", flush=True)
            print(f"  design B corrected: mean err {err.mean():+.2f}, MAE {err.abs().mean():.2f};  "
                  f"design A: MAE {(df.est_A - df.truth_all).abs().mean():.2f};  "
                  f"design B uncorrected: MAE {(df.est_B_naive - df.truth_all).abs().mean():.2f}", flush=True)
    res["units"][unit] = ures
json.dump(res, open(OUT, "w"), indent=1)
