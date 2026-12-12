"""Numbers for the write-up (Overleaf, Experiment 3): total N and extrapolation D(tB) on the Qwen3-4B default pools.
CPU only, no API calls.

World (as diagnose_multilist.py): a sub-run draws B calls independently, with replacement, from the 8,000-call
default pool. The same B calls are split into K exchangeable lists of B/K calls (K = 2, 5, 10).
Truth: N_ref = types the pool contains; D(tB) = sum over pool types of 1 - (1 - p_i)^(tB), p_i = pool frequency.

Estimators of N (per sub-run):
  union      n, the number of observed types
  chapman    (n1 + 1)(n2 + 1)/(n12 + 1) - 1 on the two halves
  crc{K}     sum_obs 1/pi_hat(Z), 1/pi_hat = 1 + O(Z), O = ((K-1)/(2K)) q_(1)^2 / q_(2) (J = 2; K = 2 is
             q10 q01 / q11 under exchangeable lists, the two-list estimator); q_(r) = nu(R = r | Z) from a
             multinomial logistic regression with classes 1, 2, >2, cross-fitted over two random halves of the
             observed types. Z = core-sentence log-prob and mode similarity of ONE random item per type.
  crc{K}_noz the same without Z (Chao 1987 for K occasions)
  true_pi    sum_obs 1/pi_true, pi_true = 1 - (1 - p)^B (check of the world)
Estimators of D(tB), t = 2, 4, 11:
  union      n
  chapman    N_C [1 - (1 - n/N_C)^t]            (one capture probability n/N_C for every type)
  crc{K}     sum_obs w_t(pi_hat), w_t(pi) = [1 - (1 - pi)^t]/pi
  knowsum    n + smoothed Good-Toulmin with (t - 1) B more calls (k = 8), as diagnose_multilist.sgt
Writes data/paper_idea_check.json (median, 10% and 90% quantile of estimate / truth).

usage: .venv/bin/python -I scripts/paper_idea_check.py [--reps 100]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load  # noqa: E402
from diagnose_mech import pool  # noqa: E402
from diagnose_multilist import sgt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KS = (2, 5, 10)
TS = (2, 4, 11)


def odds(q1, q2, K):
    return (K - 1) / (2 * K) * q1 ** 2 / np.maximum(q2, 1e-300)


def crc_inv_pi(X, R, K, rng):
    """1/pi_hat = 1 + O(Z) for each observed type, cross-fitted over two halves; None if a class is missing."""
    y = np.minimum(R, 3)
    fold = rng.permutation(len(y)) % 2
    out = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        if not all((y[tr] == r).any() for r in (1, 2)):
            return None
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr])
        P = m.predict_proba(X[te])
        cls = list(m.classes_)
        out[te] = 1 + odds(P[:, cls.index(1)], P[:, cls.index(2)], K)
    return out


def w_t(inv_pi, t):
    pi = 1 / inv_pi
    return (1 - (1 - pi) ** t) / pi


def task(q, tag, B, reps, seed):
    d = load(ROOT / "data/qwen_mech", q, tag)
    P = pool(d, "default")
    T, ty, ioc = d["T"], d["ty"], d["item_of_call"]
    p = np.bincount(ty[ioc[P][ioc[P] >= 0]], minlength=T) / len(P)
    ref = p > 0
    truth = {"N": float(ref.sum())}
    truth.update({f"D{t}": float((1 - (1 - p[ref]) ** (t * B)).sum()) for t in TS})
    pi_true = 1 - (1 - p) ** B
    feats = np.c_[d["item"]["lp_title"][:, 1], d["item"]["mode_sim_raw"]]
    rng = np.random.default_rng(seed)
    acc = {}
    for _ in range(reps):
        calls = P[rng.integers(len(P), size=B)]
        it = ioc[calls]
        valid = it >= 0
        pos = np.arange(B)[valid]
        tv = ty[it[valid]]
        cnt = np.bincount(tv, minlength=T)
        O = cnt > 0
        n = int(O.sum())
        perm = rng.permutation(len(tv))                              # one random observed item per type
        tt, first = np.unique(tv[perm], return_index=True)
        one = np.full(T, -1)
        one[tt] = it[valid][perm[first]]
        X = feats[one[O]]
        half = pos < B // 2
        RA, RB = np.bincount(tv[half], minlength=T) > 0, np.bincount(tv[~half], minlength=T) > 0
        NC = (RA.sum() + 1) * (RB.sum() + 1) / ((RA & RB).sum() + 1) - 1
        e = {"N|union": n, "N|chapman": NC, "N|true_pi": float((1 / pi_true[O]).sum())}
        for t in TS:
            e[f"D{t}|union"] = n
            e[f"D{t}|chapman"] = NC * (1 - (1 - n / NC) ** t)
            e[f"D{t}|knowsum"] = sgt(cnt, t=t - 1, k=8)
        for K in KS:
            lid = pos // (B // K)
            R = np.bincount(np.unique(tv * K + lid) // K, minlength=T)[O]
            f = np.bincount(R, minlength=3)
            if f[2] > 0:                                             # without Z: q_(r) = f_r / n
                inv = np.full(n, 1 + odds(f[1] / n, f[2] / n, K))
                e[f"N|crc{K}_noz"] = float(inv.sum())
                for t in TS:
                    e[f"D{t}|crc{K}_noz"] = float(w_t(inv, t).sum())
            inv = crc_inv_pi(X, R, K, rng)
            if inv is not None:
                e[f"N|crc{K}"] = float(inv.sum())
                for t in TS:
                    e[f"D{t}|crc{K}"] = float(w_t(inv, t).sum())
        for k, v in e.items():
            acc.setdefault(k, []).append(float(v))
    r = {"q": q, "mapping": tag, "B": B, "truth": truth, "reps": reps}
    for k, v in acc.items():
        v = np.array(v) / truth[k.split("|")[0]]
        r[k] = {"med": float(np.median(v)), "q10": float(np.quantile(v, .1)), "q90": float(np.quantile(v, .9)),
                "mean": float(v.mean()), "n": len(v)}
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr08")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    tasks = [(q, t, int(B)) for q in a.qs.split(",") for t in a.tags.split(",") for B in a.budgets.split(",")]
    res = Parallel(n_jobs=a.jobs, backend="multiprocessing")(
        delayed(task)(q, t, B, a.reps, 7000 + k) for k, (q, t, B) in enumerate(tasks))
    json.dump(res, open(ROOT / "data/paper_idea_check.json", "w"), indent=1)
    for r in res:
        print(r["q"], r["mapping"], r["B"], r["truth"]["N"],
              {k: round(v["med"], 2) for k, v in r.items() if isinstance(v, dict) and "med" in v}, flush=True)
