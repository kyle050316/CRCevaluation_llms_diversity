"""Mechanism-matched Z test (needs {q}_logprob_own.jsonl; {q}_logprob_dommarg.jsonl optional).
Same sub-run world as diagnose_mech.py (independent calls with replacement from each list's own pool), on the
designs where both lists come from one pool, plus iid as a check (there lp_own = lp_canon by construction):
  lp_own      log-mean-exp over a type's observed items of P(canonical | the item's own prompt)
  lp_dommarg  log-mean-exp of mean over the 30 domains of P(canonical | domain)  (dom items only)
Z uses only the items' text and each call's recorded condition, no counts. Blocks are fixed in advance:
each Z alone, and all of them together.
Writes data/qwen_mech/diagnose_ownz_{q}.json.
"""
import argparse, json, sys
from pathlib import Path
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_mech import dependence, task

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_mech")
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--designs", default="iid,dom_dom,per_per")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    D = Path(a.data)
    qs, tags, designs = a.qs.split(","), a.tags.split(","), a.designs.split(",")
    budgets = list(map(int, a.budgets.split(",")))
    blk = {q: ["lp_lme", "lp_canon", "mode_sim", "lp_own"]
           + (["lp_dommarg"] if (D / f"{q}_logprob_dommarg.jsonl").exists() else []) for q in qs}
    deps = Parallel(n_jobs=min(a.jobs, 4), backend="multiprocessing")(
        delayed(dependence)(str(D), q, t) for q in qs for t in tags)
    for x in deps:
        for pn, R2 in x["R2_by_pool"].items():
            print(x["q"], x["mapping"], f"Z R2 ({pn} pool):", {k: round(v, 2) for k, v in R2.items()}, flush=True)
    tasks = [(q, t, g, B) for q in qs for t in tags for g in designs for B in budgets]
    res = Parallel(n_jobs=a.jobs, verbose=2, backend="multiprocessing")(
        delayed(task)(str(D), q, t, g, B, a.reps if B < 3200 else max(a.reps // 2, 10), 3000 + k, blk[q])
        for k, (q, t, g, B) in enumerate(tasks))
    res = [r for r in res if r is not None]
    for q in qs:
        json.dump({"blocks": blk[q], "R2": [{"mapping": x["mapping"], "R2_by_pool": x["R2_by_pool"]} for x in deps
                                            if x["q"] == q], "runs": [r for r in res if r["q"] == q]},
                  open(D / f"diagnose_ownz_{q}.json", "w"), indent=1)
    for r in res:
        keys = ["obs", "chapman"] + [f"fixed_{b}" for b in r["blocks"]] + ["fixed_all", "cvsel", "true_pi"]
        print(f"{r['q']}{r['mapping']} {r['design']:8s} B={r['B']:5d} N={r['N_ref']:4d} " + " ".join(
            f"{k.replace('fixed_', '')}={r[k + '_med'] / r['N_ref']:.2f}" for k in keys if k + "_med" in r))
    print("done")
