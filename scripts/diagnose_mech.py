"""Two-list designs with different mechanisms (data/qwen_mech: default 8,000 calls + dom, per, mod 4,000 each,
clustered jointly). Sub-runs are independent calls (with replacement) from each list's own pool:
  iid      : A = default, B = default            (the current design; truth = types of the default pool)
  dom      : A = default, B = random-domain prompts
  per      : A = default, B = persona system prompts
  mod      : A = default, B = another model (Qwen2.5-3B-Instruct, default prompt)
  dom_per  : A = random-domain, B = persona
  dom_dom, per_per, mod_mod : both lists from the same non-default pool (independent given the type; the
             truth is that pool's types; tests whether a flatter idea distribution alone helps)
Truth for a design = types reachable from either of its two pools ("ideas either mechanism can produce").
Per design and granularity:
  dependence  corr of log(1 + count) across the union's types; overlap ratio
              rho_LP = N * sum pA pB / (sum pA * sum pB)  (> 1: positive dependence, Chapman too low;
              < 1: negative, Chapman too high; = 1: independent); share of types reachable only by A / B
  estimates   obs, chapman, true_pi, fixed_<Z> for lp_lme, lp_canon, mode_sim, all, cvsel (as diagnose_big)
  style check mean core-sentence log-prob of a type's default items minus its list-B items
Writes data/qwen_mech/diagnose_mech_{q}.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load, run_task, cv_r2

STREAMS = {"default": ["A1", "B1", "A2", "B2", "C1", "C2", "C3", "C4"], "dom": ["D1", "D2", "D3", "D4"],
           "per": ["P1", "P2", "P3", "P4"], "mod": ["M1", "M2", "M3", "M4"]}
DESIGNS = {"iid": ("default", "default"), "dom": ("default", "dom"), "per": ("default", "per"),
           "mod": ("default", "mod"), "dom_per": ("dom", "per"),
           "dom_dom": ("dom", "dom"), "per_per": ("per", "per"), "mod_mod": ("mod", "mod")}
BUDGETS_RHO = (100, 200, 400, 800, 1600, 3200)


def pool(d, name):
    return np.where(np.isin(d["call_stream"], STREAMS[name]))[0]


def counts(d, P):
    it = d["item_of_call"][P]
    return np.bincount(d["ty"][it[it >= 0]], minlength=d["T"])


def dependence(D, q, tag):
    d = load(D, q, tag)
    out = {}
    lt = d["item"]["lp_title"][:, 1]
    for name, (a, b) in DESIGNS.items():
        if len(pool(d, a)) == 0 or len(pool(d, b)) == 0:
            continue
        KA, KB = counts(d, pool(d, a)), counts(d, pool(d, b))
        U = (KA + KB) > 0
        pA, pB = KA[U] / len(pool(d, a)), KB[U] / len(pool(d, b))
        r = {"N_union": int(U.sum()), "only_A": int(((KA > 0) & (KB == 0)).sum()),
             "only_B": int(((KA == 0) & (KB > 0)).sum()), "both": int(((KA > 0) & (KB > 0)).sum()),
             "corr_log1p": float(np.corrcoef(np.log1p(KA[U]), np.log1p(KB[U]))[0, 1]) if a != b else 1.0,
             "rho_LP": float(U.sum() * (pA * pB).sum() / (pA.sum() * pB.sum()))}
        for B in BUDGETS_RHO:                       # same ratio with inclusion probabilities at budget B
            iA, iB = 1 - (1 - pA) ** (B // 2), 1 - (1 - pB) ** (B // 2)
            r[f"rho_B{B}"] = float(U.sum() * (iA * iB).sum() / (iA.sum() * iB.sum()))
        if a != b:                                  # style check on types with items from both pools
            ia = np.zeros(len(d["ty"]), bool); ib = np.zeros(len(d["ty"]), bool)
            ia[d["item_of_call"][pool(d, a)][d["item_of_call"][pool(d, a)] >= 0]] = True
            ib[d["item_of_call"][pool(d, b)][d["item_of_call"][pool(d, b)] >= 0]] = True
            ma = np.bincount(d["ty"][ia], lt[ia], d["T"]) / np.maximum(np.bincount(d["ty"][ia], minlength=d["T"]), 1)
            mb = np.bincount(d["ty"][ib], lt[ib], d["T"]) / np.maximum(np.bincount(d["ty"][ib], minlength=d["T"]), 1)
            both = (KA > 0) & (KB > 0)
            r["lp_title_A_minus_B"] = float(np.mean(ma[both] - mb[both]))
            if "lp_canon" in d["item"]:
                lc = d["item"]["lp_canon"][:, 1]
                ca = np.bincount(d["ty"][ia], lc[ia], d["T"]) / np.maximum(np.bincount(d["ty"][ia], minlength=d["T"]), 1)
                cb = np.bincount(d["ty"][ib], lc[ib], d["T"]) / np.maximum(np.bincount(d["ty"][ib], minlength=d["T"]), 1)
                r["lp_canon_A_minus_B"] = float(np.mean(ca[both] - cb[both]))
        out[name] = r
    # Z information per pool: CV R^2 of log K (that pool's counts) on each block (all items of each type)
    from diagnose_big import type_feats
    R2p = {}
    for pn in STREAMS:
        P = pool(d, pn)
        if len(P) == 0:
            continue
        K = counts(d, P); ref = K > 0
        sel = np.zeros(len(d["ty"]), bool)
        sel[d["item_of_call"][P][d["item_of_call"][P] >= 0]] = True
        Bk = type_feats(d, sel, ref)
        keys = [k for k in ("lp_lme", "lp_canon", "mode_sim", "lp_own", "lp_dommarg") if k in Bk]
        R2 = {k: cv_r2(Bk[k][ref], np.log(K[ref])) for k in keys}
        R2["all"] = cv_r2(np.concatenate([Bk[k] for k in keys], 1)[ref], np.log(K[ref]))
        R2p[pn] = R2
    return {"q": q, "mapping": tag, "designs": out, "R2_default_pool": R2p["default"], "R2_by_pool": R2p}


def task(D, q, tag, design, B, reps, seed, blocks):
    d = load(D, q, tag)
    a, b = DESIGNS[design]
    if len(pool(d, a)) == 0 or len(pool(d, b)) == 0:
        return None
    r = run_task(D, q, tag, B, reps, seed, blocks=blocks, pools=(pool(d, a), pool(d, b)), d=d)
    r["design"] = design
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_mech")
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--designs", default=",".join(DESIGNS))
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--blocks", default="lp_lme,lp_canon,mode_sim")
    a = ap.parse_args()
    D = str(Path(a.data))
    qs, tags, designs = a.qs.split(","), a.tags.split(","), a.designs.split(",")
    budgets, blocks = list(map(int, a.budgets.split(","))), a.blocks.split(",")
    deps = Parallel(n_jobs=min(a.jobs, 4), backend="multiprocessing")(
        delayed(dependence)(D, q, t) for q in qs for t in tags)
    for x in deps:
        for pn, R2 in x["R2_by_pool"].items():
            print(x["q"], x["mapping"], f"Z R2 ({pn} pool):", {k: round(v, 2) for k, v in R2.items()})
        for n, r in x["designs"].items():
            print(f"   {n:8s} " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    tasks = [(q, t, g, B) for q in qs for t in tags for g in designs for B in budgets]
    res = Parallel(n_jobs=a.jobs, verbose=2, backend="multiprocessing")(
        delayed(task)(D, q, t, g, B, a.reps if B < 3200 else max(a.reps // 2, 10), 2000 + k, blocks)
        for k, (q, t, g, B) in enumerate(tasks))
    res = [r for r in res if r is not None]
    for q in qs:
        json.dump({"dependence": [x for x in deps if x["q"] == q], "runs": [r for r in res if r["q"] == q]},
                  open(Path(D) / f"diagnose_mech_{q}.json", "w"), indent=1)
    keys = ["obs", "chapman"] + [f"fixed_{b}" for b in blocks] + ["fixed_all", "cvsel", "true_pi"]
    for r in res:
        print(f"{r['q']}{r['mapping']} {r['design']:8s} B={r['B']:5d} N={r['N_ref']:4d} " + " ".join(
            f"{k.replace('fixed_', '')}={r[k + '_med'] / r['N_ref']:.2f}" for k in keys if k in r))
    print("done")
