"""Estimate the total number of idea types N from whole pools (all calls, no sub-runs), for several examples.
Method: docs/multilist_method.md (S-DRK with exchangeable lists). CPU only, no API calls.

Examples
  Qwen3-4B family (data/qwen_mech): Q1, Q2; pools default (Qwen3-4B, 8,000 calls), dom (random domain), per
    (persona), mod (Qwen2.5-3B), 4,000 calls each; one idea per call
  GPT-6.2-sol (data/gpt_mech): Q1; pools default and dom, 200 calls of 20 ideas each
  each at both granularities (dist < 0.12, dist < 0.08)
Lists are groups of calls. A type is caught by a list if any idea in any of its calls maps to the type.

Per example
  n, f1, f2, f3      observed types; types caught by exactly 1, 2, 3 lists when every call is its own list
  J2 (K)             S-DRK J = 2 without X: n + ((K-1)/K) f1^2 / (2 f2), the K-list Chao estimator. It is a lower
                     bound in this design (docs/multilist_method.md, section 4). K = 10, 20: mean over 20 random
                     partitions of the calls; K = M: every call its own list, with Chao's (1987) log-normal 95%
                     interval
  J2x (K)            the same with X (Qwen only): core-sentence log-prob and mode similarity of ONE random item
                     per type, three-class softmax for R in {1, 2, >= 3}
  J3 (K)             no highest-order interaction among three lists, without X (not a bound; unstable when f3 is
                     small)
  N(delta)           one-sided sensitivity: n + (J2 - n) e^delta for delta = 0.5, 1 (K = M)
  D(2M)              expected types at double the budget: ours N_J2 [1 - (1 - n/N_J2)^2] (K = M), and the
                     Good-Toulmin check n + f1 - f2 + f3 - ...
  D(tM), t = 2, 4, 11  ours N_J2 [1 - (1 - n/N_J2)^t] vs KnowSum n + SGT((t - 1) M more calls, k = 8)
  growth            J2 (K = M) on nested random subsamples of M/8, M/4, M/2 and M calls
Writes data/estimate_total.json.
"""
import json, sys
from math import comb, exp, log, sqrt
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load
from diagnose_mech import pool
from diagnose_multilist import fit_q, log_odds, sgt

RNG = np.random.default_rng(7)
PARTS = 20


def caught(calls, K, T, perm=None):
    """R (lists catching each type) for calls = list of int arrays of type ids, split into K lists."""
    M = len(calls)
    order = perm if perm is not None else np.arange(M)
    lid = np.empty(M, int)
    for k, idx in enumerate(np.array_split(order, K)):
        lid[idx] = k
    t = np.concatenate([c for c in calls]) if M else np.array([], int)
    l = np.concatenate([np.full(len(c), lid[i]) for i, c in enumerate(calls)])
    return np.bincount(np.unique(t * K + l) // K, minlength=T)


def j2(f, n, K):
    if f[2] > 0:
        return n + (K - 1) / K * f[1] ** 2 / (2 * f[2])
    return n + (K - 1) / K * f[1] * (f[1] - 1) / 2          # bias-corrected form when f2 = 0


def j3(f, n, K):
    if K < 3 or f[2] == 0 or f[3] == 0:
        return None
    c = comb(K, 2) ** 3 / (K ** 3 * comb(K, 3))             # exact integers first, then one float
    return n + c * float(f[1]) ** 3 * float(f[3]) / float(f[2]) ** 3


def chao_ci(f, n, K):
    """Chao (1987) variance and log-normal 95% interval for the K-occasion estimator."""
    if f[2] == 0:
        return None
    A, r = (K - 1) / K, f[1] / f[2]
    f0 = A * f[1] ** 2 / (2 * f[2])
    var = f[2] * (A / 2 * r ** 2 + A ** 2 * r ** 3 + A ** 2 / 4 * r ** 4)
    C = exp(1.96 * sqrt(log(1 + var / f0 ** 2)))
    return [n + f0 / C, n + f0 * C]


def j2x(X, R, K):
    q = fit_q(X, R, 2)
    if q is None:
        return None
    return float(np.sum(1 + np.exp(log_odds(q, K, 2))))


def analyse(name, calls, T, X=None):
    """calls: list of arrays of type ids (unique within a call). X: per-type features or None."""
    M = len(calls)
    out = {"example": name, "calls": M}
    R = caught(calls, M, T)
    O = R > 0
    n = int(O.sum())
    f = np.bincount(R[O], minlength=4)
    out.update(n=n, f1=int(f[1]), f2=int(f[2]), f3=int(f[3]))
    est = {}
    for K in (10, 20, M):
        if K > M:
            continue
        reps = [None] if K == M else [RNG.permutation(M) for _ in range(PARTS)]
        v2, v3, vx = [], [], []
        for perm in reps:
            RK = caught(calls, K, T, perm)[O]
            fK = np.bincount(RK, minlength=4)
            v2.append(j2(fK, n, K))
            x3 = j3(fK, n, K)
            if x3 is not None:
                v3.append(x3)
            if X is not None:
                xx = j2x(X[O], RK, K)
                if xx is not None:
                    vx.append(xx)
        key = "M" if K == M else str(K)
        est[f"J2|{key}"] = float(np.mean(v2))
        if v3:
            est[f"J3|{key}"] = float(np.mean(v3))
        if vx:
            est[f"J2x|{key}"] = float(np.mean(vx))
    out["est"] = est
    out["ci_J2|M"] = chao_ci(f, n, M)
    N2 = est["J2|M"]
    out["sens"] = {str(dl): n + (N2 - n) * exp(dl) for dl in (0.5, 1.0)}
    out["D2M_ours"] = N2 * (1 - (1 - n / N2) ** 2)
    out["D2M_goodtoulmin"] = float(n + sum((-1) ** (r + 1) * c for r, c in enumerate(np.bincount(R[O])) if r >= 1))
    out["D"] = {str(t): {"ours": N2 * (1 - (1 - n / N2) ** t), "knowsum": sgt(R, t=t - 1, k=8)} for t in (2, 4, 11)}
    perm = RNG.permutation(M)
    growth = {}
    for frac in (8, 4, 2, 1):
        sub = [calls[i] for i in perm[: M // frac]]
        Rs = caught(sub, len(sub), T)
        Os = Rs > 0
        fs = np.bincount(Rs[Os], minlength=4)
        growth[str(M // frac)] = {"n": int(Os.sum()), "J2": j2(fs, int(Os.sum()), len(sub))}
    out["growth"] = growth
    return out


def qwen_examples():
    res = []
    for q in ("q1", "q2"):
        for tag in ("_thr12", "_thr08"):
            d = load("data/qwen_mech", q, tag)
            T, ty, ioc = d["T"], d["ty"], d["item_of_call"]
            feats = np.c_[d["item"]["lp_title"][:, 1], d["item"]["mode_sim_raw"]]
            for pn, label in (("default", "Qwen3-4B default"), ("dom", "Qwen3-4B random domain"),
                              ("per", "Qwen3-4B persona"), ("mod", "Qwen2.5-3B default")):
                P = pool(d, pn)
                calls = [np.array([ty[ioc[c]]]) if ioc[c] >= 0 else np.array([], int) for c in P]
                items = ioc[P][ioc[P] >= 0]
                perm = RNG.permutation(len(items))                 # one random item per type
                tt, first = np.unique(ty[items][perm], return_index=True)
                X = np.zeros((T, feats.shape[1]))
                X[tt] = feats[items[perm[first]]]
                r = analyse(f"{label}, {q.upper()}, {tag[1:]}", calls, T, X)
                r.update(model=label, q=q, mapping=tag, pool=pn)
                res.append(r)
                print(fmt(r), flush=True)
    return res


def gpt_examples():
    res = []
    for tag in ("_thr12", "_thr08"):
        calls = {}
        for line in open(f"data/gpt_mech/q1_types{tag}.jsonl"):
            r = json.loads(line)
            if r["valid"] and r["type_id"] >= 0:
                calls.setdefault(r["stream"], {}).setdefault(r["call_index"], set()).add(r["type_id"])
        T = 1 + max(t for s in calls.values() for c in s.values() for t in c)
        for stream, label in (("G1", "GPT-6.2-sol default"), ("H1", "GPT-6.2-sol random domain")):
            cl = [np.array(sorted(c)) for _, c in sorted(calls[stream].items())]
            r = analyse(f"{label}, Q1, {tag[1:]}", cl, T)
            r.update(model=label, q="q1", mapping=tag, pool=stream)
            res.append(r)
            print(fmt(r), flush=True)
    return res


def fmt(r):
    e, ci = r["est"], r["ci_J2|M"]
    g = " ".join(f"{k}:{v['J2']:.0f}" for k, v in r["growth"].items())
    s = (f"{r['example']:42s} M={r['calls']:5d} n={r['n']:5d} f1={r['f1']:5d} f2={r['f2']:4d} f3={r['f3']:4d} | "
         + " ".join(f"{k}={v:.0f}" for k, v in e.items())
         + (f" | 95% [{ci[0]:.0f}, {ci[1]:.0f}]" if ci else "")
         + f" | d=.5:{r['sens']['0.5']:.0f} d=1:{r['sens']['1.0']:.0f}"
         + f" | D(2M) ours {r['D2M_ours']:.0f} GT {r['D2M_goodtoulmin']:.0f} | growth {g} | "
         + " ".join(f"D({t}M) ours {v['ours']:.0f} KS {v['knowsum']:.0f}" for t, v in r["D"].items()))
    return s


if __name__ == "__main__":
    res = qwen_examples() + gpt_examples()
    json.dump(res, open("data/estimate_total.json", "w"), indent=1)
    print("done")
