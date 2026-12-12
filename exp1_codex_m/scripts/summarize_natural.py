"""One table over all natural-list pairings: results/natural_main_*.json (+ diag_dep_*.json for odds ratios).

usage: python -I summarize_natural.py RESULTS_DIR OUT_CSV
"""
import glob
import json
import sys

import pandas as pd

RES, OUT = sys.argv[1:3]
orr = {}
for p in sorted(glob.glob(f"{RES}/diag_dep_*.json")):
    for k, v in json.load(open(p))["pairs"].items():
        x, y = k.split("+")
        orr[frozenset([x, y])] = dict(v, cap={x: v["capA"], y: v["capB"]})
rows = []
for p in sorted(glob.glob(f"{RES}/natural_main_*.json")):
    d = json.load(open(p))
    a, b = p.rsplit("/", 1)[1][len("natural_main_"):-5].split("_", 1)
    o = orr.get(frozenset([a, b]), {})
    rows.append({
        "pair": f"{a}+{b}", "capA": o.get("cap", {}).get(a), "capB": o.get("cap", {}).get(b),
        "OR|Z": o.get("OR_given_Z"), "OR|Z,gTP": o.get("OR_given_Z_gTP"),
        "truth": d["truth"]["prec"], "union": d["prec_union"], "Chapman": d["prec_chapman"],
        "IPW_sh": d["prec_ipw_sh"], "se_IPW": d["se_ipw_sh"], "fullw_sh": d["prec_dr_sh"],
        "se_fullw": d["se_dr_sh"], "fbZ_sh": d["prec_dr_fb_z_sh"], "IPW_tg": d["prec_ipw_tg"],
        "fullw_tg": d["prec_dr_tg"], "oracle_pi_gTP": d["prec_oracle_pi_g"],
        "pihat_U": d["mean_pi_hat_U"], "pi_oracle_U": d["mean_pi_oracle_U"],
        "Nhat_IPW/K": d["N_ipw"] / d["truth"]["K"], "neg_w11_share": d["neg_profile_share_sh"],
        "balance_p": d["balance_p"]})
df = pd.DataFrame(rows).sort_values("IPW_sh", ascending=False)
df.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))
