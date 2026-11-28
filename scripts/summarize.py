"""Compact table of estimates across granularity variants (CPU only)."""
import json, sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
variants = sys.argv[1:] or ["", "_recheck"]
f = lambda x: "  NA " if x is None else (f"{x:6.1f}" if isinstance(x, float) else f"{x:6d}")
for q in ["q1", "q2"]:
    for v in variants:
        p = DATA / f"{q}_estimates{v}.json"
        if not p.exists():
            continue
        s = json.load(open(p))
        print(f"\n== {q} types{v or '(judge)'}  types_total={s['types_total']}  "
              f"top10_share={s['top10_share']:.3f}  R2(log count~Z)={s['R2_logcount_on_Z']:.2f}")
        print("     B  valid  obs   n10  n01  n11   f1  f2 | chapman knowsum8  ipw_panel ipw_panel_cap ipw_nosplit | panel_chap")
        for r in s["results"]:
            f1, f2, _ = r["f1_f2_f3"]
            print(f"{r['B']:6d} {r['valid_items']:6d} {r['two_list']:4d} {r['n10']:4d} {r['n01']:4d} {r['n11']:4d} "
                  f"{f1:4d} {f2:3d} | {f(r.get('chapman'))} {f(r.get('knowsum_k8'))}    {f(r.get('crc_panel'))}  "
                  f"{f(r.get('crc_panel_capped'))}       {f(r.get('crc_nosplit'))}   | {f(r.get('panel_chapman'))}")
        ci = s["results"][-1].get("cond_indep_test")
        if ci:
            print("   B=1600 cond-indep check:", {k: round(x, 3) for k, x in ci.items()})
