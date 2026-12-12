"""Summarise simulation runs: bias / MAE / RMSE (precision, percentage points) and CI coverage.

usage: python -I summarize_sim.py SIM_CSV OUT_CSV
"""
import sys

import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
EST = [
    ("union", "prec_union", None),
    ("Chapman", "prec_chapman", None),
    ("strat. Chapman (shared)", "prec_schap", None),
    ("strat. Chapman (target)", "prec_schap_tg", None),
    ("IPW (shared)", "prec_ipw_sh", "se_ipw_sh"),
    ("full w (shared)", "prec_dr_sh", "se_dr_sh"),
    ("full w -> IPW per Z (shared)", "prec_dr_fb_z_sh", "se_dr_fb_z_sh"),
    ("full w -> IPW per item (shared)", "prec_dr_fb_item_sh", "se_dr_fb_item_sh"),
    ("IPW (target)", "prec_ipw_tg", "se_ipw_tg"),
    ("full w (target)", "prec_dr_tg", "se_dr_tg"),
    ("full w -> IPW per Z (target)", "prec_dr_fb_z_tg", "se_dr_fb_z_tg"),
    ("IPW with true pi (oracle)", "prec_ipw_true", None),
]
rows = []
for mech, d in df.groupby("mech"):
    t = d.true_prec.iloc[0]
    for name, col, se in EST:
        e = d[col] - t
        r = dict(mech=mech, estimator=name, bias=e.mean(), MAE=e.abs().mean(),
                 RMSE=np.sqrt((e ** 2).mean()), SD=d[col].std())
        if se is not None:
            r["coverage95"] = ((d[col] - 1.96 * d[se] <= t) & (t <= d[col] + 1.96 * d[se])).mean()
        rows.append(r)
    # N_hat vs K (list-independence check, no g involved)
    K = d.K.iloc[0]
    for name, col in [("N: IPW", "N_ipw"), ("N: full w", "N_dr"), ("N: Chapman", "N_chapman")]:
        e = 100 * (d[col] - K) / K
        rows.append(dict(mech=mech, estimator=name + " (rel. err %)", bias=e.mean(), MAE=e.abs().mean(),
                         RMSE=np.sqrt((e ** 2).mean()), SD=e.std()))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False)
diag = df.groupby("mech")[["neg_profile_share_sh", "neg_weight_share_sh", "clipped_share_sh", "mean_p1", "mean_p2"]].mean()
pd.set_option("display.width", 200)
for mech, d in out.groupby("mech", sort=False):
    print(f"\n=== {mech}  (true precision {df.true_prec.iloc[0]:.2f}%)  "
          + "  ".join(f"{k}={v:.3f}" for k, v in diag.loc[mech].items()))
    print(d.drop(columns="mech").round(3).to_string(index=False))
