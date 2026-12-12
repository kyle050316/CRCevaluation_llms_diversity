"""Two-list CRC estimators for evaluating a fixed model g on a pool of candidate facts.

Notation (per item i, cluster = head entity):
  label_i  true / false (hidden; used only for the oracle and for scoring)
  g_i      1 if the target model says "true"
  R1_i,R2_i capture by list A / B (only true facts can be captured: lists are verified)
Observed pool U = {R1 + R2 >= 1}.  D = sum g (known).  Targets: TP, N (= #true facts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

PI_MIN = 0.02  # floor on the estimated inclusion probability (reported when hit)


# ---------------------------------------------------------------------------
# design matrix
# ---------------------------------------------------------------------------
NUM = ["deg_h", "deg_t", "fan_hr", "len_ext_h", "n_cand", "cov_t_in_h", "cov_h_in_t"]


def design(items: pd.DataFrame, top_types: int = 20) -> np.ndarray:
    parts = [pd.get_dummies(items.r, prefix="r", dtype=float)]
    for col in ["type_h", "type_t"]:
        keep = items[col].value_counts().index[:top_types]
        parts.append(pd.get_dummies(items[col].where(items[col].isin(keep), "other"), prefix=col, dtype=float))
    num = items[NUM].astype(float).copy()
    num["n_cand"] = np.log(num["n_cand"])
    num = (num - num.mean()) / num.std().replace(0, 1)
    return pd.concat(parts + [num], axis=1).values


# ---------------------------------------------------------------------------
# nuisance: three-class model for the capture pattern among observed items
# ---------------------------------------------------------------------------
def _fit_predict(X_tr, y_tr, X_te, C):
    """Return s10, s01, s11 for X_te (classes coded 0=10, 1=01, 2=11)."""
    out = np.full((len(X_te), 3), np.nan)
    classes = np.unique(y_tr)
    if len(classes) == 1:
        out[:] = 0.0
        out[:, classes[0]] = 1.0
        return out
    if C == "cv":
        from sklearn.linear_model import LogisticRegressionCV
        m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], cv=3, scoring="neg_log_loss", max_iter=1000)
    else:
        m = LogisticRegression(C=C, max_iter=1000)
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_te)
    out[:] = 1e-6
    out[:, m.classes_] = p
    return out / out.sum(1, keepdims=True)


def crossfit_q(X, pattern, groups, fit_mask, eval_mask, n_folds=2, C=1.0, seed=0):
    """Cross-fitted s = (s10, s01, s11) on eval_mask rows, folds by cluster.

    Rows used for fitting: fit_mask & other folds.  Predictions only for eval_mask rows.
    """
    s = np.full((len(X), 3), np.nan)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(uniq, rng.integers(0, n_folds, len(uniq))))
    fold = np.array([fold_of[gid] for gid in groups])
    for k in range(n_folds):
        tr = fit_mask & (fold != k)
        te = eval_mask & (fold == k)
        if te.sum() == 0:
            continue
        s[te] = _fit_predict(X[tr], pattern[tr], X[te], C)
    return s


def q_from_s(s):
    s10, s01, s11 = s[:, 0], s[:, 1], s[:, 2]
    q1, q2, q12 = s10 + s11, s01 + s11, s11
    pi = q12 / (q1 * q2)  # <= 1 automatically since s10*s01 >= 0
    return q1, q2, q12, pi


def weights(R1, R2, s):
    """All weight variants for observed items (rows with R1+R2>=1)."""
    q1, q2, q12, pi = q_from_s(s)
    clipped = pi < PI_MIN
    pi = np.maximum(pi, PI_MIN)
    ipw = 1.0 / pi
    dr = (R1 / q1 + R2 / q2 - R1 * R2 / q12) / pi
    w11 = (1.0 / q1 + 1.0 / q2 - 1.0 / q12) / pi           # weight a doubly captured item would get
    dr_fb_z = np.where(w11 < 0, ipw, dr)                      # switch per covariate profile
    dr_fb_item = np.where(dr < 0, ipw, dr)                    # naive per-item switch (biased)
    return dict(ipw=ipw, dr=dr, dr_fb_z=dr_fb_z, dr_fb_item=dr_fb_item,
                neg_profile=(w11 < 0), clipped=clipped)


# ---------------------------------------------------------------------------
# Chapman-type baselines
# ---------------------------------------------------------------------------
def chapman(n1, n2, n11):
    return (n1 + 1) * (n2 + 1) / (n11 + 1) - 1


def chapman_factor(R1, R2):
    n1, n2, n11 = R1.sum(), R2.sum(), (R1 * R2).sum()
    nu = n1 + n2 - n11
    return chapman(n1, n2, n11) / nu if nu > 0 else np.nan


def stratified_chapman_tp(R1, R2, hit, strata, min_obs=30):
    """TP estimate: per stratum inflation factor (from all observed items) times observed hits.
    Strata with fewer than min_obs observed items are pooled."""
    obs = (R1 + R2) > 0
    cnt = pd.Series(strata[obs]).value_counts()
    small = set(cnt[cnt < min_obs].index)
    st = np.array([("_pooled" if x in small else x) for x in strata])
    tp, n = 0.0, 0.0
    for v in np.unique(st[obs]):
        m = obs & (st == v)
        f = chapman_factor(R1[m], R2[m])
        tp += f * hit[m].sum()
        n += f * m.sum()
    return tp, n


def stratified_chapman_target(R1, R2, hit, strata, min_obs=30):
    """Chapman applied directly to g's observed hits within each stratum."""
    m0 = ((R1 + R2) > 0) & (hit == 1)
    cnt = pd.Series(strata[m0]).value_counts()
    small = set(cnt[cnt < min_obs].index)
    st = np.array([("_pooled" if x in small else x) for x in strata])
    tp = 0.0
    for v in np.unique(st[m0]):
        m = m0 & (st == v)
        tp += chapman(R1[m].sum(), R2[m].sum(), (R1[m] * R2[m]).sum())
    return tp


# ---------------------------------------------------------------------------
# cluster-robust linearised standard errors
# ---------------------------------------------------------------------------
def cluster_se_ratio(num_i, den_i, groups):
    """SE of sum(num)/sum(den) with cluster-level linearisation."""
    est = num_i.sum() / den_i.sum()
    df = pd.DataFrame({"g": groups, "phi": num_i - est * den_i})
    phi = df.groupby("g").phi.sum().values
    k = len(phi)
    return est, np.sqrt(k / (k - 1) * (phi ** 2).sum()) / den_i.sum()


def cluster_se_total(x_i, groups):
    tot = x_i.sum()
    df = pd.DataFrame({"g": groups, "x": x_i})
    xs = df.groupby("g").x.sum().values
    k = len(xs)
    return tot, np.sqrt(k / (k - 1) * ((xs - xs.mean()) ** 2).sum())


# ---------------------------------------------------------------------------
# one full evaluation
# ---------------------------------------------------------------------------
def evaluate(items, X, R1, R2, n_folds=2, seed=0, extra=None, C=1.0):
    """Return a dict of estimates (precision in %, recall in %, N_hat, and diagnostics).

    items must contain: h (cluster), g, label, r.
    R1, R2: capture indicators (0 for false items).
    """
    g = items.g.values.astype(float)
    groups = items.h.values
    obs = (R1 + R2) > 0
    pattern = np.where(R1 * R2 == 1, 2, np.where(R1 == 1, 0, 1))
    D = g.sum()
    hit = g * obs                                   # observed hits of g (all true)
    res = {"D": D, "obs_hits": hit.sum(), "n_obs": obs.sum()}

    # shared nuisance: fit on all observed items
    s_sh = crossfit_q(X, pattern, groups, obs, obs, n_folds, C=C, seed=seed)
    # target-specific nuisance: fit only on g's observed hits (= h added to Z)
    tgt = obs & (g == 1)
    s_tg = crossfit_q(X, pattern, groups, tgt, tgt, n_folds, C=C, seed=seed)

    for tag, s, rows in [("sh", s_sh, obs), ("tg", s_tg, tgt)]:
        W = weights(R1[rows], R2[rows], s[rows])
        for name in ["ipw", "dr", "dr_fb_z", "dr_fb_item"]:
            w = np.zeros(len(g))
            w[rows] = W[name]
            num = w * g
            prec, se = cluster_se_ratio(num, g, groups)
            res[f"prec_{name}_{tag}"] = 100 * prec
            res[f"se_{name}_{tag}"] = 100 * se
            res[f"TP_{name}_{tag}"] = num.sum()
            if tag == "sh":
                N_hat, _ = cluster_se_total(w, groups)
                res[f"N_{name}"] = N_hat
                rec, rse = cluster_se_ratio(num, w, groups)
                res[f"rec_{name}"] = 100 * rec
                res[f"rse_{name}"] = 100 * rse
        res[f"neg_profile_share_{tag}"] = float(W["neg_profile"].mean())
        res[f"clipped_share_{tag}"] = float(W["clipped"].mean())
        res[f"neg_weight_share_{tag}"] = float((W["dr"] < 0).mean())

    # baselines
    res["prec_union"] = 100 * hit.sum() / D
    f = chapman_factor(R1[obs], R2[obs])
    res["prec_chapman"] = 100 * f * hit.sum() / D
    res["N_chapman"] = f * obs.sum()
    tp_sc, n_sc = stratified_chapman_tp(R1, R2, hit, items.r.values)
    res["prec_schap"] = 100 * tp_sc / D
    res["N_schap"] = n_sc
    res["prec_schap_tg"] = 100 * stratified_chapman_target(R1, R2, hit, items.r.values) / D
    if extra is not None:
        res.update(extra)
    return res
