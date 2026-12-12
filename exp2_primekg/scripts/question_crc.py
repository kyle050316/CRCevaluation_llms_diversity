"""Design B on PrimeKG: each model is asked only the drugs that a list covers (a drug is covered by a list if the
list holds at least one verified indication of it), and the precision denominator is extrapolated to the other
drugs with a drug-level two-list CRC:
    rho(Z_d) = s11 / (s11 + s10 s01) from a multinomial logistic regression of the drug's capture pattern on
               drug-level covariates (DrugBank targets, SIDER side effects, drug-drug interactions, PubMed papers),
               cross-fitted over five folds of drugs;
    Pred_hat = sum over covered asked drugs of |g_d| / rho_hat(Z_d);
    precision = TP_hat / Pred_hat with TP_hat from the fact-level CRC-IPW of run_two.py (unchanged).
Also: drug-level Chapman (no Z) and an oracle that fits P(drug covered | Z_d) on all drugs (uses the truth).

usage: python -I question_crc.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

ROOT = R.ROOT
PI_MIN = 0.02
T = R.truth()["T"]
drugs = np.array(sorted(R.truth()["drugs"]))
dd, _, dp, _ = R.node_feats()
X = np.column_stack([np.log1p(dd[c].reindex(drugs).fillna(0).values) for c in dd.columns]
                    + [np.log1p(dp.reindex(drugs).fillna(0).values)])
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
folds = np.random.default_rng(0).integers(0, 5, len(drugs))
held = set(__import__("json").load(open(ROOT / "work/kge/heldout.json"))["heldout"])
s = pd.read_csv(ROOT / "results/two_final_summary.csv")
BUILDERS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]


def crossfit_rho(cov, pat):
    s_ = np.full((len(drugs), 3), np.nan)
    for k in range(5):
        tr, te = cov & (folds != k), cov & (folds == k)
        m = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], pat[tr])
        p = np.full((te.sum(), 3), 1e-6)
        p[:, m.classes_] = m.predict_proba(X[te])
        s_[te] = p / p.sum(1, keepdims=True)
    rho = s_[:, 2] / (s_[:, 2] + s_[:, 0] * s_[:, 1])
    return np.maximum(rho, PI_MIN)


def oracle_cover(cov):
    p = np.zeros(len(drugs))
    for k in range(5):
        tr, te = folds != k, folds == k
        p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], cov[tr]).predict_proba(X[te])[:, 1]
    return np.maximum(p, PI_MIN)


for a in ["BXh2", "BXh1"]:
    A, B = R3.load_set3(a) & T, R3.load_set3("LR") & T
    dA, dB = {p[0] for p in A}, {p[0] for p in B}
    inA = np.array([d in dA for d in drugs]); inB = np.array([d in dB for d in drugs])
    cov = inA | inB
    pat = np.where(inA & inB, 2, np.where(inA, 0, 1))
    rho = crossfit_rho(cov, pat)
    por = oracle_cover(cov)
    n1, n2, n11 = inA.sum(), inB.sum(), (inA & inB).sum()
    chap = (n1 + 1) * (n2 + 1) / (n11 + 1) - 1
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(np.column_stack([inA, X]), inB)
    print(f"\nlist 1 = {a}: drugs {len(drugs)}, covered {cov.sum()}, CRC drugs {(1 / rho[cov]).sum():.0f}, "
          f"Chapman drugs {chap:.0f}, oracle {(cov / por).sum():.0f}, drug-level OR|Z {np.exp(lr.coef_[0][0]):.2f}")
    rows = []
    for bn in BUILDERS:
        M = R.load_set(bn)
        asked = np.array([d in held for d in drugs]) if bn.startswith("KR") else np.ones(len(drugs), bool)
        gd = pd.Series([p[0] for p in M]).value_counts().reindex(drugs).fillna(0).values
        tp_d = pd.Series([p[0] for p in M & T]).value_counts().reindex(drugs).fillna(0).values
        ca = cov & asked
        pred_all, pred_B = gd[asked].sum(), gd[ca].sum()
        row = dict(model=bn, truth_all=100 * tp_d[asked].sum() / pred_all, truth_cov=100 * tp_d[ca].sum() / pred_B)
        f_chap = (asked.sum() * chap / len(drugs)) / ca.sum()        # Chapman: one inflation factor for drugs
        for z in ["base", "lit"]:
            r = s[(s.A == a) & (s.Z == z) & (s.builder == bn) & (s.estimator == "ipw")].iloc[0]
            tph = r.prec * len(M)
            row[f"A_{z}"] = 100 * r.prec
            row[f"Bnaive_{z}"] = 100 * tph / pred_B
            row[f"Bchap_{z}"] = 100 * tph / (pred_B * f_chap)
            row[f"Bcrc_{z}"] = 100 * tph / (gd[ca] / rho[ca]).sum()
            row[f"Boracle_{z}"] = 100 * tph / (gd[ca] / por[ca]).sum()
        rows.append(row)
    df = pd.DataFrame(rows)
    print(df.round(1).to_string(index=False))
    for c in [c for c in df.columns if c not in ("model", "truth_all", "truth_cov")]:
        print(f"  {c}: mean rel. error LLM {((df[c] / df.truth_all - 1)[:3] * 100).mean():+.1f}%, "
              f"RotatE {((df[c] / df.truth_all - 1)[3:] * 100).mean():+.1f}%")
