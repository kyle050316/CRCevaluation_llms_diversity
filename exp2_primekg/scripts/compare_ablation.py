"""2 x 2 ablation of Z: LLM probes (yes / no) x held-out pair-level literature (yes / no).
usage: python -I compare_ablation.py
Every run: ideal lists, 4 list settings, 200 drug + 200 drug x disease bootstraps, no contraindication counts.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("nop_base", "no probe, no held-out lit"), ("p_nolit", "probe only"),
        ("nop_lit", "held-out lit only"), ("lit_final", "probe + held-out lit")]
KEEP = ["union", "ipw2_AB", "ll2bh"]

rows, diag = [], []
for tag, lab in RUNS:
    f = ROOT / f"results/{tag}_summary.csv"
    if not f.exists():
        continue
    s = pd.read_csv(f)
    s = s[s.estimator.isin(KEEP)].copy()
    s["Z"] = lab
    s["grp"] = ["RotatE" if b.startswith("KR") else "LLM" for b in s.builder]
    s["w2"] = (s.ci2_hi - s.ci2_lo) / s.truth * 100
    s["C3"] = s.C
    s["Nerr"] = s.N / s.N_truth - 1
    rows.append(s)
    for k, d in json.load(open(ROOT / f"results/{tag}_detail.json")).items():
        diag.append({"Z": lab, "set": k, "logOR_AB|C=0": d["logOR_AB|C=0"], "logOR_AB|C=1": d["logOR_AB|C=1"],
                     "logOR_AC|B=0": d["logOR_AC|B=0"], "logOR_BC|A=0": d["logOR_BC|A=0"], "threeway": d["threeway"]})
df = pd.concat(rows)
order = [lab for _, lab in RUNS if lab in set(df.Z)]


def agg(sub):
    return pd.Series({"rel_err%": sub.rel_err.mean() * 100, "|rel_err|%": sub.rel_err.abs().mean() * 100,
                      "cover_drug": f"{int(sub.covers.sum())}/{len(sub)}",
                      "cover_2way": f"{int(sub.covers2.sum())}/{len(sub)}", "width_2way%": sub.w2.mean()})


pd.set_option("display.width", 200)
print("== pooled over the 4 list settings ==")
for e in KEEP:
    t = df[df.estimator == e].groupby(["grp", "Z"], sort=False).apply(agg).round(1)
    print(f"\n-- {e}"); print(t.reindex(order, level=1).to_string())
print("\n== ll2bh / ipw2_AB RotatE rel. error % by C list ==")
t = df[(df.grp == "RotatE") & df.estimator.isin(["ipw2_AB", "ll2bh"])].pivot_table(
    index=["estimator", "C3"], columns="Z", values="rel_err", aggfunc="mean").mul(100).round(1)
print(t[order].to_string())
print("\n== N relative error % (ipw2_AB, ll2bh; mean over builders) ==")
t = df[df.estimator.isin(["ipw2_AB", "ll2bh"])].pivot_table(index=["estimator", "A", "C3"], columns="Z",
                                                            values="Nerr", aggfunc="mean").mul(100).round(1)
print(t[order].to_string())
print("\n== truth checks (validation only, use T): conditional log OR given Z ==")
d = pd.DataFrame(diag)
print(d.pivot_table(index="set", columns="Z", values=["logOR_AB|C=0", "threeway"], sort=False)
      .reindex(columns=order, level=1).round(2).to_string())
