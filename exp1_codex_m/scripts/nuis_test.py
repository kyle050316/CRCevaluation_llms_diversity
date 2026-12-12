"""Compare nuisance settings (folds, regularisation) on a few simulation mechanisms.

usage: python -I nuis_test.py WORK_DIR OUT_CSV REPS JOBS
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402
import sim  # noqa: E402  (reuses items, X, probs)

WORK, OUT, REPS, JOBS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
SETTINGS = [(2, 1.0), (5, 1.0), (5, 0.1), (5, "cv")]
MECHS = ["S2_covariate", "S4_g_corr", "S5_low_capture"]


def one(mech, rep, folds, C):
    rng = np.random.default_rng(10_000 * sim.MECHS.index(mech) + rep)
    u = rng.normal(size=len(sim.items))
    p1, p2 = sim.probs(mech, u)
    R1 = (rng.random(len(sim.items)) < p1).astype(float) * sim.pos
    R2 = (rng.random(len(sim.items)) < p2).astype(float) * sim.pos
    return crc.evaluate(sim.items, sim.X, R1, R2, n_folds=folds, seed=rep, C=C,
                        extra={"mech": mech, "rep": rep, "setting": f"{folds}fold_C{C}"})


res = Parallel(n_jobs=JOBS)(delayed(one)(m, r, f, c) for m in MECHS for r in range(REPS) for f, c in SETTINGS)
df = pd.DataFrame(res)
df.to_csv(OUT, index=False)
t = sim.TRUE_PREC
rows = []
for (mech, st), d in df.groupby(["mech", "setting"]):
    for col in ["prec_ipw_sh", "prec_dr_sh", "prec_dr_fb_z_sh", "prec_ipw_tg", "prec_dr_fb_z_tg"]:
        e = d[col] - t
        rows.append(dict(mech=mech, setting=st, est=col, bias=e.mean(), RMSE=np.sqrt((e ** 2).mean())))
print(pd.DataFrame(rows).pivot_table(index=["mech", "est"], columns="setting", values=["bias", "RMSE"]).round(2).to_string())
