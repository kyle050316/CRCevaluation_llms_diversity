"""Two cheap alternative list designs, run on the existing linked data.

(1) merge correlated lists: all six LLM lists -> one list, paired with the rule list
(2) independence by design: list B = a random audit (each pool item labelled with probability p),
    paired with an LLM list; compared with estimating directly from the audit sample alone.

usage: python -I alt_lists.py LINKED_PKL OUT_CSV
"""
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

PKL, OUT = sys.argv[1:3]
items = pd.read_pickle(PKL).reset_index(drop=True)
X = crc.design(items)
y, g = items.label.values, items.g.values
K, D, TP = y.sum(), g.sum(), (g & y).sum()
truth = 100 * TP / D
llm = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem"]
items["R_llmall"] = items[[f"R_{n}" for n in llm]].max(axis=1)
print(f"truth precision {truth:.2f}  K {K}  capture of true facts: all-LLM union "
      f"{items.R_llmall[y == 1].mean():.3f}, rule {items.R_struct[y == 1].mean():.3f}")


def run(a, b):
    r = crc.evaluate(items, X, items[f"R_{a}"].values, items[f"R_{b}"].values, n_folds=5, seed=0, C="cv")
    return r


rows = []
for a, b in [("llmall", "struct"), ("llama", "struct")]:
    r = run(a, b)
    rows.append(dict(design=f"{a}+{b}", p=np.nan, seed=0, prec_ipw=r["prec_ipw_sh"], se_ipw=r["se_ipw_sh"],
                     prec_fbz=r["prec_dr_fb_z_sh"], N_ipw=r["N_ipw"], prec_chapman=r["prec_chapman"],
                     prec_ipw_tg=r["prec_ipw_tg"]))
    print(rows[-1])


def audit(listname, p, seed):
    rng = np.random.default_rng(1000 + seed)
    S = rng.random(len(items)) < p
    RB = (S & (y == 1)).astype(float)
    r = crc.evaluate(items, X, items[f"R_{listname}"].values, RB, n_folds=5, seed=seed, C="cv")
    sg = S & (g == 1)
    return dict(design=f"{listname}+audit", p=p, seed=seed, prec_ipw=r["prec_ipw_sh"], se_ipw=r["se_ipw_sh"],
                prec_fbz=r["prec_dr_fb_z_sh"], N_ipw=r["N_ipw"], prec_chapman=r["prec_chapman"],
                prec_ipw_tg=r["prec_ipw_tg"], se_ipw_tg=r["se_ipw_tg"], prec_dr_tg=r["prec_dr_tg"], prec_direct=100 * y[sg].mean(), se_direct=100 * np.sqrt(y[sg].mean() * (1 - y[sg].mean()) / sg.sum()),
                N_HT=y[S].sum() / p, n_labels=int(S.sum()))


jobs = [(ln, p, s) for ln in ["llama", "llmall"] for p in [0.02, 0.05, 0.10] for s in range(20)]
rows += Parallel(n_jobs=6)(delayed(audit)(*j) for j in jobs)
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
au = df[df.design.str.endswith("audit")]
summ = au.groupby(["design", "p"]).agg(
    labels=("n_labels", "mean"), ipw_bias=("prec_ipw", lambda v: v.mean() - truth), ipw_sd=("prec_ipw", "std"),
    ipw_cover=("prec_ipw", lambda v: np.nan), direct_bias=("prec_direct", lambda v: v.mean() - truth),
    direct_sd=("prec_direct", "std"), N_ipw_relerr=("N_ipw", lambda v: (v.mean() - K) / K),
    N_ipw_sd=("N_ipw", lambda v: v.std() / K), N_HT_sd=("N_HT", lambda v: v.std() / K))
summ["tg_bias"] = au.groupby(["design", "p"]).prec_ipw_tg.mean() - truth
summ["tg_sd"] = au.groupby(["design", "p"]).prec_ipw_tg.std()
summ["tg_cover"] = au.assign(c=np.abs(au.prec_ipw_tg - truth) <= 1.96 * au.se_ipw_tg).groupby(["design", "p"]).c.mean()
summ["drtg_bias"] = au.groupby(["design", "p"]).prec_dr_tg.mean() - truth
cov = au.assign(c=np.abs(au.prec_ipw - truth) <= 1.96 * au.se_ipw).groupby(["design", "p"]).c.mean()
summ["ipw_cover"] = cov
pd.set_option("display.width", 200)
print(summ.round(3).to_string())
