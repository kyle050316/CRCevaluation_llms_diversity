"""Two-list estimates for the write-up: A = PubTator3 'treat' on a random 1/4 (BXh2) or 1/8 (BXh1) of PubMed,
B = Llama-3.1-8B reading 20 abstracts per drug (LR); ideal lists (verified: only true pairs kept).

Z variants (all label-free): base | + LLM probes | + held-out literature count | + both.
Estimators (weights w on the observed pool A u B; TP = sum_{hit} w, N = sum w, precision = TP / |g|):
  union        w = 1                                    (pooled candidates treated as complete)
  chapman      w = N_Chapman / |pool|                   (no covariates)
  chapman_grp  same within each MeSH disease category
  ipw          w = 1 / pi_hat(Z)                         (q fitted once, shared by all builders)
  full_w       w = (R1/q1 + R2/q2 - R1 R2/q12) / pi_hat (the paper's estimator (5), shared q)
  ipw_h        w = 1 / pi_hat(Z, h_g)                    (q refitted per builder with its hit indicator in Z)
Intervals: 200 drug-cluster and 200 drug x disease (pigeonhole) bootstrap draws, q refitted in every draw.

usage: python -I run_two.py --boot 200 --workers 10 --tag two_final
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

ROOT = R.ROOT
BUILDERS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
ZVAR = {"base": ([], False), "probe": (["qwen7", "llama8"], False), "lit": ([], True),
        "probe_lit": (["qwen7", "llama8"], True)}


def estimate(pat, X, clu, grp, H, gcols, n_rep=5, seed=0):
    pi_s, q1, q2, q12, _ = R.fit_pattern(X, pat, clu, n_rep=n_rep, seed=seed)
    r1 = (pat != 1).astype(float); r2 = (pat != 0).astype(float)
    Wsh = {"union": np.ones(len(pat)), "chapman": 1 / R.chapman_pi(pat), "chapman_grp": 1 / R.chapman_pi(pat, grp),
           "ipw": 1 / pi_s, "full_w": (1 / pi_s) * (r1 / q1 + r2 / q2 - r1 * r2 / np.maximum(q12, 1e-12))}
    out = {}
    for j in range(H.shape[1]):
        h = H[:, j]
        Xh = np.column_stack([X, h, h[:, None] * X[:, gcols]])
        pi_h, *_ = R.fit_pattern(Xh, pat, clu, n_rep=n_rep, seed=seed)
        W = dict(Wsh); W["ipw_h"] = 1 / pi_h
        out[j] = {k: (float(np.sum(w * h)), float(np.sum(w))) for k, w in W.items()}
    return out


_G = {}


def _init(state):
    _G.update(state)


def _boot(arg):
    bi, mode = arg
    g = _G
    if mode == "twoway":
        rng = np.random.default_rng(5000 + bi)
        cd = np.bincount(rng.integers(0, g["n_drugs"], g["n_drugs"]), minlength=g["n_drugs"])
        cs = np.bincount(rng.integers(0, g["n_dis"], g["n_dis"]), minlength=g["n_dis"])
        ii = np.repeat(np.arange(len(g["pat"])), cd[g["pool_d"]] * cs[g["pool_s"]])
        cl = g["pool_d"][ii]
        nMb = [float(np.sum(cd[md] * cs[ms])) for md, ms in g["M_idx"]]
    else:
        rng = np.random.default_rng(1000 + bi)
        cd = np.bincount(rng.integers(0, g["n_drugs"], g["n_drugs"]), minlength=g["n_drugs"])
        # drug-cluster bootstrap: copy j of drug d gets its own cluster id so cross-fitting splits copies apart
        reps = cd[g["pool_d"]]
        ii = np.repeat(np.arange(len(g["pat"])), reps)
        copy = np.concatenate([np.arange(r) for r in reps]) if len(reps) else np.array([], int)
        cl = g["pool_d"][ii] * 1000 + copy
        nMb = [float(np.sum(cd[md])) for md, _ in g["M_idx"]]
    e = estimate(g["pat"][ii], g["X"][ii], cl, g["grp"][ii], g["H"][ii], g["gcols"], n_rep=1, seed=bi)
    return {j: {k: v[0] / nMb[j] for k, v in d.items()} for j, d in e.items()}


def run_setting(a, zname, n_boot, workers):
    probes, held = ZVAR[zname]
    R.PROBES[:] = probes; R3.HELDOUT_LIT = held
    T = R.truth()["T"]
    A, B = R3.load_set3(a) & T, R3.load_set3("LR") & T
    pool = sorted(A | B)
    pat = np.array([0 if (p in A and p not in B) else 1 if (p in B and p not in A) else 2 for p in pool])
    X, grp, names = R3.build_X(pool, (a, "LR"))
    gcols = [i for i, n in enumerate(names) if n.startswith("g_")]
    clu = np.array([p[0] for p in pool])
    Ms = [R3.load_set3(bn) for bn in BUILDERS]
    H = np.column_stack([np.array([p in M for p in pool]).astype(float) for M in Ms])
    est = estimate(pat, X, clu, grp, H, gcols)
    all_drugs = sorted(R.truth()["drugs"]); all_dis = sorted(R.truth()["dis"])
    di = {d: i for i, d in enumerate(all_drugs)}; si = {u: i for i, u in enumerate(all_dis)}
    state = {"pat": pat, "X": X, "grp": grp, "H": H, "gcols": gcols, "n_drugs": len(all_drugs), "n_dis": len(all_dis),
             "pool_d": np.array([di[p[0]] for p in pool]), "pool_s": np.array([si[p[1]] for p in pool]),
             "M_idx": [(np.array([di[p[0]] for p in M]), np.array([si[p[1]] for p in M])) for M in Ms]}
    b1, b2 = [], []
    if n_boot:
        with Pool(workers, initializer=_init, initargs=(state,)) as pp:
            b1 = pp.map(_boot, [(i, "drug") for i in range(n_boot)])
            b2 = pp.map(_boot, [(i, "twoway") for i in range(n_boot)])
    rows = []
    for j, bn in enumerate(BUILDERS):
        M = Ms[j]; tp = len(M & T)
        for k, (TPh, Nh) in est[j].items():
            prec, trp = TPh / len(M), tp / len(M)
            s1 = [b[j][k] for b in b1]; s2 = [b[j][k] for b in b2]
            lo1, hi1 = np.percentile(s1, [2.5, 97.5]) if s1 else (np.nan, np.nan)
            lo2, hi2 = np.percentile(s2, [2.5, 97.5]) if s2 else (np.nan, np.nan)
            rows.append({"A": a, "Z": zname, "builder": bn, "estimator": k, "prec": prec, "truth": trp,
                         "rel_err": prec / trp - 1, "ci_lo": lo1, "ci_hi": hi1, "covers": lo1 <= trp <= hi1,
                         "ci2_lo": lo2, "ci2_hi": hi2, "covers2": lo2 <= trp <= hi2, "rec": TPh / Nh,
                         "rec_truth": tp / len(T), "N": Nh, "N_truth": len(T), "nM": len(M),
                         "hits_in_pool": int(H[:, j].sum()), "true_hits": tp})
    info = {"A": a, "Z": zname, "n_pool": len(pool), "cells": np.bincount(pat, minlength=3).tolist(),
            "cov_A": len(A) / len(T), "cov_B": len(B) / len(T), "Z_names": names}
    print(info["A"], zname, "pool", len(pool), "cells", info["cells"], flush=True)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", default="BXh2,BXh1")
    ap.add_argument("--z", default="base,probe,lit,probe_lit")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="two_final")
    x = ap.parse_args()
    rows, infos = [], []
    for a in x.lists.split(","):
        for z in x.z.split(","):
            r, i = run_setting(a, z, x.boot, x.workers)
            rows += r; infos.append(i)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/{x.tag}_summary.csv", index=False)
    json.dump(infos, open(ROOT / f"results/{x.tag}_detail.json", "w"), indent=1)
    df["grp"] = np.where(df.builder.str.startswith("KR"), "RotatE", "LLM")
    pd.set_option("display.width", 220)
    print(df.groupby(["estimator", "grp", "Z"]).agg(rel=("rel_err", "mean"), cov=("covers", "mean"),
                                                    cov2=("covers2", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
