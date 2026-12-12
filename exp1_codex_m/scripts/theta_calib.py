"""CRC with a dependence parameter: theta = conditional odds ratio of the two lists among true facts.

Independence (theta = 1) gives the paper's pi = q12 / (q1 q2) = s11 / (s11 + s10 s01).
With odds ratio theta:  P00 = theta * P10 * P01 / P11   =>   pi_theta = s11 / (s11 + theta * s10 * s01).
theta is not identified from the lists; here it is estimated on a labelled SOURCE set of head entities
(logistic regression R_B ~ R_A + Z among true facts) and carried over to the unlabelled TARGET set.
Also: (i) transfer the capture model P(captured | Z) fitted on source true facts (all, or g's true positives);
(ii) recalibrate CRC's pi-hat with the source labels: logit P(captured) = a + b logit(pi-hat), applied to the target.

usage: python -I theta_calib.py LINKED_PKL OUT_CSV
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

PKL, OUT = sys.argv[1:3]
items = pd.read_pickle(PKL).reset_index(drop=True)
LLM = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem"]
items["R_llmall"] = items[[f"R_{n}" for n in LLM]].max(axis=1)
X = crc.design(items)
y, g = items.label.values == 1, items.g.values == 1
heads = items.h.values
uh = np.unique(heads)
rng = np.random.default_rng(0)
deg_head = items.groupby("h").deg_h.first()
splits = {
    "random 50%": set(rng.choice(uh, len(uh) // 2, replace=False)),
    "random 10%": set(rng.choice(uh, len(uh) // 10, replace=False)),
    "popular -> long-tail": set(deg_head[deg_head >= deg_head.median()].index),
}


def theta_hat(A, B, m):
    a, b = items[f"R_{A}"].values[m] == 1, items[f"R_{B}"].values[m] == 1
    fit = LogisticRegression(C=10, max_iter=5000).fit(np.column_stack([X[m], a]), b)
    return float(np.exp(fit.coef_[0][-1]))


rows = []
for split, src_heads in splits.items():
    src = np.isin(heads, list(src_heads))
    tgt = ~src
    D_t, D_s = g[tgt].sum(), g[src].sum()
    truth = 100 * (g & y & tgt).sum() / D_t
    src_prec = 100 * (g & y & src).sum() / D_s          # labelled-source baseline
    for A, B in [("qtext", "qmem"), ("qwen", "llama"), ("llmall", "struct")]:
        R1, R2 = items[f"R_{A}"].values == 1, items[f"R_{B}"].values == 1
        obs = R1 | R2
        pattern = np.where(R1 & R2, 2, np.where(R1, 0, 1))
        m = tgt & obs
        s = crc.crossfit_q(X, pattern, heads, m, m, 5, C="cv", seed=0)
        s10, s01, s11 = s[:, 0], s[:, 1], s[:, 2]
        hit = tgt & obs & g
        # CRC pi-hat on the source too (fitted on source observed items), for recalibration
        ms = src & obs
        ss = crc.crossfit_q(X, pattern, heads, ms, src & y, 5, C="cv", seed=0)
        pi_src = np.clip(crc.q_from_s(ss)[3], 1e-4, 1 - 1e-4)
        pi_tgt = np.clip(crc.q_from_s(s)[3], 1e-4, 1 - 1e-4)
        lg = lambda p: np.log(p / (1 - p))  # noqa: E731
        trans = {}
        for tag, fm in [("", src & y), (" (g's TPs)", src & y & g)]:
            cm = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=3, scoring="neg_log_loss", max_iter=2000)
            cm.fit(X[fm], obs[fm].astype(int))
            p_tr = np.maximum(cm.predict_proba(X[hit])[:, 1], crc.PI_MIN)
            trans["transfer capture model" + tag] = 100 * (1 / p_tr).sum() / D_t
            rc = LogisticRegression(C=1e4, max_iter=2000).fit(lg(pi_src[fm])[:, None], obs[fm].astype(int))
            p_rc = np.maximum(rc.predict_proba(lg(pi_tgt[hit])[:, None])[:, 1], crc.PI_MIN)
            trans["recalibrated CRC pi" + tag] = 100 * (1 / p_rc).sum() / D_t
        th_s = theta_hat(A, B, src & y)                  # from the labelled source
        th_t = theta_hat(A, B, tgt & y)                  # oracle: from the target's own labels
        est = {}
        for name, th in [("CRC theta=1", 1.0), ("CRC theta from source", th_s), ("CRC theta oracle", th_t)]:
            pi = np.maximum(s11 / (s11 + th * s10 * s01), crc.PI_MIN)
            est[name] = 100 * (1 / pi[hit]).sum() / D_t
        rows.append(dict(split=split, pair=f"{A}+{B}", n_src_heads=len(src_heads), truth=truth,
                         source_precision=src_prec, theta_src=th_s, theta_tgt=th_t, **est, **trans))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(df.round(2).to_string(index=False))
