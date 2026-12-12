"""Drug-cluster vs drug x disease (two-way) bootstrap intervals, per estimator (from a run_crc3.py --twoway summary).
usage: python -I compare_boot.py lit_final
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "lit_final"
s = pd.read_csv(ROOT / f"results/{tag}_summary.csv")
s["w1"] = (s.ci_hi - s.ci_lo) / s.truth * 100
s["w2"] = (s.ci2_hi - s.ci2_lo) / s.truth * 100
s["grp"] = ["RotatE" if b.startswith("KR") else "LLM" for b in s.builder]
s["abs_rel"] = s.rel_err.abs() * 100
keep = ["union", "ipw2_AB", "ipw3h_2a_AC|B", "ll2b", "ll2bh"]
s = s[s.estimator.isin(keep)]
out = s.groupby(["estimator", "grp"], sort=False).agg(
    rel_err=("rel_err", lambda x: round(x.mean() * 100, 1)), abs_rel=("abs_rel", "mean"),
    cover_drug=("covers", "sum"), cover_2way=("covers2", "sum"), n=("covers", "size"),
    width_drug=("w1", "mean"), width_2way=("w2", "mean")).round(1)
print(out.reindex(keep, level=0).to_string())
print()
s["set"] = s.A + "+" + s.C
print(s[s.estimator.isin(["ipw2_AB", "ll2bh"])].pivot_table(index=["set", "estimator"], columns="builder",
      values="rel_err", sort=False).mul(100).round(1).to_string())
