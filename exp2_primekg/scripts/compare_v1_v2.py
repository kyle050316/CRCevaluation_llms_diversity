"""Experiment 2 before (v1) and after (v2) the two preprocessing fixes:
  1. PubTator drug ids: add the MeSH ids PubTator3 uses (add_pt_ids.py) -> list 1 and the popularity counts change;
  2. list 2: Llama reads whole abstracts instead of the first 1,200 characters.
Prints list statistics on T (uses the truth) and, from run_two.py, mean relative errors and interval coverage of
precision and recall for the LLM and RotatE models.

usage: python -I compare_v1_v2.py V1_SUMMARY_CSV V2_SUMMARY_CSV [V1_LISTS_DIR]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

v1, v2 = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
T = R.truth()["T"]


def list_stats(tag):
    B = R3.load_set3("LR") & T
    rows = []
    for a in ["BXh2", "BXh1"]:
        A = R3.load_set3(a) & T
        n11, n10, n01 = len(A & B), len(A - B), len(B - A)
        n00 = len(T) - len(A | B)
        rows.append(dict(version=tag, A=a, cov_A=len(A) / len(T), cov_B=len(B) / len(T), both=n11, union=len(A | B),
                         cov_union=len(A | B) / len(T), OR=n11 * n00 / (n10 * n01),
                         drugs_A=len({p[0] for p in A}), drugs_B=len({p[0] for p in B})))
    return rows


print(pd.DataFrame(list_stats("current")).round(3).to_string(index=False))

for v in (v1, v2):
    v["grp"] = np.where(v.builder.str.startswith("KR"), "RotatE", "LLM")
    v["rec_err"] = v.rec / v.rec_truth - 1
keys = ["A", "Z", "estimator", "grp"]
agg = lambda v: v.groupby(keys).agg(prec=("rel_err", "mean"), rec=("rec_err", "mean"), cov1=("covers", "sum"),
                                    cov2=("covers2", "sum"), n=("covers", "size"), N=("N", "first"))
m = agg(v1).join(agg(v2), lsuffix="_v1", rsuffix="_v2").reset_index()
for c in ["prec_v1", "prec_v2", "rec_v1", "rec_v2"]:
    m[c] = 100 * m[c]
pd.set_option("display.width", 250)
for est in ["ipw", "full_w", "ipw_h", "chapman", "union"]:
    print(f"\n== {est}: mean relative error (%) of precision and recall; CI coverage (drug / drug x disease), of n")
    cols = ["A", "Z", "grp", "prec_v1", "prec_v2", "rec_v1", "rec_v2", "cov1_v1", "cov1_v2", "cov2_v1", "cov2_v2", "n_v1",
            "N_v1", "N_v2"]
    print(m[m.estimator == est][cols].round(1).to_string(index=False))
