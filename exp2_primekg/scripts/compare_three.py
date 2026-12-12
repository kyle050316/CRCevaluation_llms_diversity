"""Two lists vs three lists, per list setting (from a run_crc3.py summary).

Primary three-list estimator fixed in advance (PROTOCOL_3list.md §4.2): 2a with (A, C | B = 0), shared and
builder-specific. 2b estimators are reported as sensitivity. The two-list baseline is IPW with A and B only.
usage: python -I compare_three.py three_ll
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "three_ll"
s = pd.read_csv(ROOT / f"results/{tag}_summary.csv")
det = json.load(open(ROOT / f"results/{tag}_detail.json"))
s["set"] = s.A + "+" + s.B + "+" + s.C
s["width_rel"] = (s.ci_hi - s.ci_lo) / s.truth * 100
LLM, KGE = ["Q14", "Q14W", "L8M"], ["KR5", "KR10", "KR25"]
EST = ["union", "ipw2_AB", "ipw3_2a_AC|B", "ipw3h_2a_AC|B", "ipw3_2b", "ipw3h_2b", "ll2b", "ll2bh"]
rows = []
for st, g in s.groupby("set", sort=False):
    d = det[st.replace("+", "|")]
    for e in EST:
        x = g[g.estimator == e]
        l, k = x[x.builder.isin(LLM)], x[x.builder.isin(KGE)]
        rows.append({"setting": st, "OR_2a": round(2.718281828 ** d["logOR_AC|B=0"], 2),
                     "threeway": round(d["threeway"], 2), "estimator": e,
                     "N_err%": round((x.N.iloc[0] / x.N_truth.iloc[0] - 1) * 100, 1),
                     "LLM_MAE_pp": round(l.err.abs().mean() * 100, 1), "LLM_cover": int(l.covers.sum()),
                     "LLM_width%": round(l.width_rel.mean(), 0),
                     "KGE_relerr%": round(k.rel_err.mean() * 100, 1), "KGE_absrel%": round(k.rel_err.abs().mean() * 100, 1),
                     "KGE_cover": int(k.covers.sum()), "KGE_width%": round(k.width_rel.mean(), 0)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / f"results/{tag}_compare.csv", index=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False))
