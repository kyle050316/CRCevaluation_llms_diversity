"""Estimate g's precision from the two natural LLM lists; oracle diagnostics that use full truth.

usage: python -I natural.py WORK_DIR LINKED_PKL LIST_A LIST_B OUT_JSON [QUERY_IDS_TXT]
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

WORK, PKL, A, B, OUT = sys.argv[1:6]
items = pd.read_pickle(PKL)
if len(sys.argv) > 6:
    ids = set(open(sys.argv[6]).read().split())
    items = items[[f"{h}|{r}" in ids for h, r in zip(items.h, items.r)]]
items = items.reset_index(drop=True)
X = crc.design(items)
R1, R2 = items[f"R_{A}"].values, items[f"R_{B}"].values
g, y = items.g.values, items.label.values
obs = (R1 + R2) > 0
K, D, TP = int(y.sum()), int(g.sum()), int((g & y).sum())
truth = dict(K=K, D=D, TP=TP, prec=100 * TP / D, rec=100 * TP / K,
             acc=100 * (1 - (D + K - 2 * TP) / len(items)))

res = crc.evaluate(items, X, R1, R2, n_folds=5, seed=0, C="cv")

# accuracy with estimated K (honest) and with the hidden K (oracle)
for name in ["ipw", "dr", "dr_fb_z"]:
    tp = res[f"TP_{name}_sh"]
    res[f"acc_{name}_Khat"] = 100 * (1 - (D + res[f"N_{name}"] - 2 * tp) / len(items))
    res[f"acc_{name}_Kknown"] = 100 * (1 - (D + K - 2 * tp) / len(items))


# --- oracle diagnostics (need the hidden labels) ---------------------------------
def crossfit_binary(Xm, ym, groups, n_folds=5, seed=0):
    uniq = np.unique(groups)
    fold_of = dict(zip(uniq, np.random.default_rng(seed).integers(0, n_folds, len(uniq))))
    fold = np.array([fold_of[x] for x in groups])
    p = np.zeros(len(ym))
    for k in range(n_folds):
        m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=3, scoring="neg_log_loss", max_iter=1000)
        m.fit(Xm[fold != k], ym[fold != k])
        p[fold == k] = m.predict_proba(Xm[fold == k])[:, 1]
    return p


posm = y == 1
pi_or = np.zeros(len(items))
pi_or[posm] = crossfit_binary(X[posm], obs[posm].astype(int), items.h.values[posm])
tpm = (y == 1) & (g == 1)
pi_or_g = np.zeros(len(items))
pi_or_g[tpm] = crossfit_binary(X[tpm], obs[tpm].astype(int), items.h.values[tpm])
hit = (g == 1) & obs
res["prec_oracle_pi"] = 100 * (1 / np.maximum(pi_or[hit], crc.PI_MIN)).sum() / D
res["prec_oracle_pi_g"] = 100 * (1 / np.maximum(pi_or_g[hit], crc.PI_MIN)).sum() / D

# pi-hat from overlap (shared) vs oracle pi on the observed items
pattern = np.where(R1 * R2 == 1, 2, np.where(R1 == 1, 0, 1))
s = crc.crossfit_q(X, pattern, items.h.values, obs, obs, 5, C="cv", seed=0)
_, _, _, pi_hat = crc.q_from_s(s[obs])
res["mean_pi_hat_U"] = float(pi_hat.mean())
res["mean_pi_oracle_U"] = float(pi_or[obs].mean())
res["true_capture_rate"] = float(obs[posm].mean())
res["capture_rate_given_g_hit"] = float(obs[tpm].mean())

# capture-pattern balance test (Assumption 3 implication): among U, is g independent of pattern given Z?
Xu, gu, pu = X[obs], g[obs], pattern[obs]
P = np.column_stack([pu == 0, pu == 1]).astype(float)
m0 = LogisticRegression(C=1e4, max_iter=5000).fit(Xu, gu)
m1 = LogisticRegression(C=1e4, max_iter=5000).fit(np.column_stack([Xu, P]), gu)
ll0 = -np.sum(np.log(np.where(gu == 1, m0.predict_proba(Xu)[:, 1], m0.predict_proba(Xu)[:, 0])))
ll1 = -np.sum(np.log(np.where(gu == 1, m1.predict_proba(np.column_stack([Xu, P]))[:, 1],
                              m1.predict_proba(np.column_stack([Xu, P]))[:, 0])))
res["balance_LR"] = float(2 * (ll0 - ll1))
res["balance_p"] = float(stats.chi2.sf(2 * (ll0 - ll1), 2))
res["balance_coef_10_vs_11"] = float(m1.coef_[0][-2])
res["balance_coef_01_vs_11"] = float(m1.coef_[0][-1])
mix = lambda m: [float((pattern[m] == k).mean()) for k in (0, 1, 2)]  # noqa: E731
res["pattern_mix_U"] = mix(obs)
res["pattern_mix_g_hits"] = mix(hit)
n10, n01, n11 = int((pattern[obs] == 0).sum()), int((pattern[obs] == 1).sum()), int((pattern[obs] == 2).sum())
res.update(n10=n10, n01=n01, n11=n11, n10xn01_gt_n11sq=bool(n10 * n01 > n11 ** 2))

# development-set baseline: g's precision on the (fully labelled) validation pool
va = pd.read_pickle(f"{WORK}/valid_pool_scored.pkl")
thr = items.groupby("r").thr_s_fwd.first()
glob = float(np.median(thr))
pv = (va.s_fwd >= va.r.map(thr).fillna(glob)).astype(int)
res["prec_dev"] = 100 * (pv & va.label).sum() / pv.sum()

per_rel = items[posm].assign(cA=R1[posm], cB=R2[posm]).groupby("r").agg(
    n=("label", "size"), capA=("cA", "mean"), capB=("cB", "mean"))
res["per_relation"] = per_rel.sort_values("n", ascending=False).head(12).round(3).to_dict("index")
res["truth"] = truth
json.dump(res, open(OUT, "w"), indent=1, default=float)

rows = [("truth", truth["prec"], None)] + [
    (lab, res[c], res.get(se)) for lab, c, se in [
        ("dev-set precision", "prec_dev", None), ("union", "prec_union", None),
        ("Chapman", "prec_chapman", None), ("strat. Chapman (shared)", "prec_schap", None),
        ("strat. Chapman (target)", "prec_schap_tg", None),
        ("IPW (shared)", "prec_ipw_sh", "se_ipw_sh"), ("full w (shared)", "prec_dr_sh", "se_dr_sh"),
        ("full w -> IPW per Z (shared)", "prec_dr_fb_z_sh", "se_dr_fb_z_sh"),
        ("IPW (target)", "prec_ipw_tg", "se_ipw_tg"), ("full w (target)", "prec_dr_tg", "se_dr_tg"),
        ("full w -> IPW per Z (target)", "prec_dr_fb_z_tg", "se_dr_fb_z_tg"),
        ("oracle pi (all positives)", "prec_oracle_pi", None),
        ("oracle pi (g's true positives)", "prec_oracle_pi_g", None)]]
print(pd.DataFrame(rows, columns=["estimator", "precision %", "SE"]).round(3).to_string(index=False))
print(f"\nK={K}  N_hat: IPW {res['N_ipw']:.0f}, full w {res['N_dr']:.0f}, Chapman {res['N_chapman']:.0f}")
print(f"capture rate of true facts {res['true_capture_rate']:.3f} | among g's TPs {res['capture_rate_given_g_hit']:.3f}")
print(f"mean pi-hat on U {res['mean_pi_hat_U']:.3f} vs oracle {res['mean_pi_oracle_U']:.3f}")
print(f"n10={n10} n01={n01} n11={n11}  negative-w11 profiles: {res['neg_profile_share_sh']:.3f}")
print(f"pattern mix U {np.round(res['pattern_mix_U'], 3)}  g-hits {np.round(res['pattern_mix_g_hits'], 3)}"
      f"  balance LR={res['balance_LR']:.1f} p={res['balance_p']:.2g}")
