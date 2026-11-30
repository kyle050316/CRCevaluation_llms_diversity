"""Total overlap (t = inf), Q1. CPU only, no API calls. Method: docs/overlap_target.md, section 6.

Target: N^cap = #{i : p_i^m > 0 and p_i^n > 0}, the number of idea types both models can produce, together with
J_inf = N^cap / N^cup and C_inf = N^cap / N^m.
World: as in diagnose_overlap.py. Each model's pool of real calls is its distribution, so the truth is the set of
types seen in both pools. A sub-run draws B calls per model with replacement. Budgets go up to the pool size.

Counts. Split each model's B calls into K lists (K = 10, or K = B: every call its own list). X_i and Y_i are the
numbers of lists of m and of n that catch type i. Q_jk = #{X = j, Y = k}, where "+" means at least 1, and
s = Q_++ = |O_m & O_n|. Write c = (K - 1)/K.
    A = c Q_1+^2 / (2 Q_2+)       shared types n saw and m missed (Chao, within the types n saw)
    D = c Q_+1^2 / (2 Q_+2)       shared types m saw and n missed
    E = c^2 Q_11^2 / (4 Q_22)     shared types both missed
When a doubleton count is 0, the bias-corrected form Q1 (Q1 - 1) / 2 (or / 4) is used.
Each term is a Cauchy-Schwarz lower bound in expectation, given independent lists.
Estimators of N^cap:
    obs         s
    chaoshared  s + A + D + E. This is the shared-species lower bound of Chao et al. (2000) and Pan, Chao & Foissner
                (2009), derived here for K exchangeable lists.
    direct      (s + A)(s + D) / s = s + A + D + A D / s. This is diagnose_overlap's direct estimator at t = inf; it
                replaces E by the independence product A D / s.
    ie          N_m + N_n - N_cup, each a K-list Chao lower bound, with the union on joint calls. With K = B this is
                the protocol's estimator.
J and C use N_m, N_n = K = B Chao lower bounds and N^cup = N_m + N_n - N^cap.
Usage: diagnose_total_overlap.py [gpt qwen | claude]   Writes data/total_overlap_check.json (gpt and qwen)
or data/total_overlap_check_claude.json.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate_total import caught, j2

REPS = 200
TAGS = ("_thr08", "_thr12", "_thr20", "_thr25")
METHODS = ("obs", "chaoshared10", "chaosharedB", "direct10", "directB", "ie10", "ieB")
rng = np.random.default_rng(17)


def chao_term(q1, q2, c):
    return c * q1 ** 2 / (2 * q2) if q2 > 0 else c * q1 * (q1 - 1) / 2


def shared_terms(X, Y, K):
    c = (K - 1) / K
    both = (X > 0) & (Y > 0)
    s = int(both.sum())
    A = chao_term(int(((X == 1) & (Y > 0)).sum()), int(((X == 2) & (Y > 0)).sum()), c)
    D = chao_term(int(((Y == 1) & (X > 0)).sum()), int(((Y == 2) & (X > 0)).sum()), c)
    q11, q22 = int(((X == 1) & (Y == 1)).sum()), int(((X == 2) & (Y == 2)).sum())
    E = c * c * (q11 ** 2 / (4 * q22) if q22 > 0 else q11 * (q11 - 1) / 4)
    return s, A, D, E


def chao_N(R, K):
    n = int((R > 0).sum())
    return j2(np.bincount(R[R > 0], minlength=4), n, K)


def estimates(sm, sn, T):
    B = len(sm)
    joint = [np.union1d(a, b) for a, b in zip(sm, sn)]
    perm = rng.permutation(B)
    out = {}
    for K, tag in ((10, "10"), (B, "B")):
        p = perm if K == 10 else None
        X, Y, U = caught(sm, K, T, p), caught(sn, K, T, p), caught(joint, K, T, p)
        s, A, D, E = shared_terms(X, Y, K)
        out["obs"] = s
        out["chaoshared" + tag] = s + A + D + E
        out["direct" + tag] = 0.0 if s == 0 else (s + A) * (s + D) / s
        out["ie" + tag] = chao_N(X, K) + chao_N(Y, K) - chao_N(U, K)
        if K == B:
            Nm, Nn = chao_N(X, K), chao_N(Y, K)
    return out, Nm, Nn


def summarise(v, truth):
    v = np.asarray(v, float)
    r = v / truth
    return {"ratio_med": float(np.median(r)), "ratio_q10": float(np.quantile(r, .1)),
            "ratio_q90": float(np.quantile(r, .9)), "ratio_mean": float(r.mean()),
            "share_below": float(np.mean(v <= truth + 1e-9))}


def run_pair(name, Pm, Pn, T, budgets):
    pm = np.bincount(np.concatenate(Pm), minlength=T) > 0
    pn = np.bincount(np.concatenate(Pn), minlength=T) > 0
    tr = {"cap": int((pm & pn).sum()), "m": int(pm.sum()), "n": int(pn.sum())}
    tr["J"] = tr["cap"] / (tr["m"] + tr["n"] - tr["cap"])
    tr["C_n|m"], tr["C_m|n"] = tr["cap"] / tr["m"], tr["cap"] / tr["n"]
    res = {"pair": name, "pool_calls": [len(Pm), len(Pn)], "truth": tr, "budgets": []}
    print(f"{name}: truth N_cap {tr['cap']}  N_m {tr['m']}  N_n {tr['n']}  J {tr['J']:.3f}", flush=True)
    for B in budgets:
        acc = {k: [] for k in METHODS}
        accJ = {k: [] for k in METHODS}
        accC = {k: [] for k in METHODS}
        for _ in range(REPS):
            sm = [Pm[j] for j in rng.integers(len(Pm), size=B)]
            sn = [Pn[j] for j in rng.integers(len(Pn), size=B)]
            e, Nm, Nn = estimates(sm, sn, T)
            for k in METHODS:
                acc[k].append(e[k])
                accJ[k].append(e[k] / (Nm + Nn - e[k]))
                accC[k].append(e[k] / Nm)
        out = {"B": B, "est": {}}
        for k in METHODS:
            out["est"][k] = {"cap": summarise(acc[k], tr["cap"]), "J": summarise(accJ[k], tr["J"]),
                             "C_n|m": summarise(accC[k], tr["C_n|m"])}
        res["budgets"].append(out)
        print(f"  B={B:5d} " + "  ".join(
            f"{k} {out['est'][k]['cap']['ratio_med']:.2f}[{out['est'][k]['cap']['ratio_q10']:.2f},"
            f"{out['est'][k]['cap']['ratio_q90']:.2f}] lb {out['est'][k]['cap']['share_below']:.2f}"
            for k in METHODS), flush=True)
        print("          J ratio: " + "  ".join(f"{k} {out['est'][k]['J']['ratio_med']:.2f}" for k in METHODS),
              flush=True)
    full, Nm, Nn = estimates(Pm[:min(len(Pm), len(Pn))], Pn[:min(len(Pm), len(Pn))], T)
    res["full_pool"] = {k: {"cap": float(full[k]), "J": float(full[k] / (Nm + Nn - full[k])),
                            "C_n|m": float(full[k] / Nm), "C_m|n": float(full[k] / Nn)} for k in METHODS}
    res["full_pool"]["N_m_chao"], res["full_pool"]["N_n_chao"] = float(Nm), float(Nn)
    print("  full pools (common size): " + "  ".join(f"{k} {full[k]:.0f}" for k in METHODS)
          + f"  N_m {Nm:.0f} N_n {Nn:.0f}", flush=True)
    return res


def pairs20(kind):
    from diagnose_overlap import PAIRS20, load_pair
    d, sa, sb, name, _ = PAIRS20[kind]
    res = []
    for tag in TAGS:
        if not Path(f"{d}/q1_types{tag}.jsonl").exists():
            continue
        T, P = load_pair(d, tag)
        r = run_pair(f"{name}, Q1, {tag[1:]}", P[sa], P[sb], T, (20, 40, 80, 160, 300, 600))
        r.update(mapping=tag, kind=kind)
        res.append(r)
    return res


def qwen_pairs():
    from diagnose_big import load
    from diagnose_mech import pool
    res = []
    for tag in TAGS:
        d = load("data/qwen_mech", "q1", tag)
        T, ty, ioc = d["T"], d["ty"], d["item_of_call"]
        P = {pn: [np.array([ty[ioc[c]]]) if ioc[c] >= 0 else np.array([], int) for c in pool(d, pn)]
             for pn in ("default", "mod")}
        r = run_pair(f"Qwen3-4B vs Qwen2.5-3B, Q1, {tag[1:]}", P["default"], P["mod"], T, (200, 400, 800, 1600, 4000))
        r.update(mapping=tag, kind="qwen")
        res.append(r)
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["gpt", "qwen"]
    res = [r for w in which for r in (qwen_pairs() if w == "qwen" else pairs20(w))]
    out = "data/total_overlap_check.json" if set(which) == {"gpt", "qwen"} else f"data/total_overlap_check_{'_'.join(which)}.json"
    json.dump(res, open(out, "w"), indent=1)
