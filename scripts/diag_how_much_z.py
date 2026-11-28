"""Diagnostics only (pool counts used on purpose; never an estimator for the paper).
S0  tail of the 8,000-call pool: singletons, doubletons, Var(log K), Chao1 on the pool.
S1  how much Z information flatness needs: Z = log K + noise sized to a target R^2, same softmax (C = 1)
    and IPW as fixed_*, on real sub-runs of the pool.
S2  how much decorrelating the two lists helps: list A ~ draws from p_A = K/M; list B ~ draws from p_B
    with corr(log p_A, log p_B) = rho and the same spread; Chapman (no Z). Truth = N_ref.
"""
import sys, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

ROOT = Path.home() / "Downloads" / "idea_overlap_pilot"
sys.path.insert(0, str(ROOT / "scripts"))
D = str(ROOT / "data" / "qwen_big")
SETS = [("q1", "_thr12"), ("q1", "_thr08"), ("q2", "_thr12"), ("q2", "_thr08")]
BUD = [200, 800, 3200]
R2S = [0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
RHOS = [1.0, 0.7, 0.4, 0.0]
REPS = 30


def s1(q, tag, B, r2, seed):
    from diagnose_big import load, labels, fit_ipw
    d = load(D, q, tag)
    T, M, ty = d["T"], d["M"], d["ty"]
    K = np.bincount(ty, minlength=T); ref = K > 0; N = ref.sum()
    rng = np.random.default_rng(seed)
    lk = np.log(np.maximum(K, 1)).astype(float)
    sd = np.sqrt(lk[ref].var() * (1 - r2) / r2)
    Z = (lk + rng.normal(0, sd, T))[:, None]
    out = []
    for _ in range(REPS):
        perm = rng.permutation(M)[:B]
        side = np.zeros(M, int); side[perm[:B // 2]] = 1; side[perm[B // 2:]] = 2
        s_it = side[d["call_of"]]
        RA = np.zeros(T, int); RB = np.zeros(T, int)
        RA[ty[s_it == 1]] = 1; RB[ty[s_it == 2]] = 1
        O = (RA + RB) > 0
        v = fit_ipw(Z[O], labels(RA, RB, O))
        if v is not None:
            out.append(v / N)
    return q, tag, B, r2, float(np.mean(out)), float(np.median(out))


def s2(q, tag, B, rho, seed):
    from diagnose_big import load
    d = load(D, q, tag)
    K = np.bincount(d["ty"], minlength=d["T"]); K = K[K > 0]; N = len(K)
    rng = np.random.default_rng(seed)
    la = np.log(K / K.sum()); za = (la - la.mean()) / la.std()
    zb = rho * za + np.sqrt(1 - rho ** 2) * rng.normal(size=N)
    pa = K / K.sum(); pb = np.exp(la.mean() + la.std() * zb); pb /= pb.sum()
    out = []
    for _ in range(REPS):
        A = rng.multinomial(B // 2, pa) > 0; Bb = rng.multinomial(B // 2, pb) > 0
        n1, n2, m = A.sum(), Bb.sum(), (A & Bb).sum()
        out.append(((n1 + 1) * (n2 + 1) / (m + 1) - 1) / N)
    return q, tag, B, rho, float(np.mean(out)), float(np.median(out))


if __name__ == "__main__":
    from diagnose_big import load
    for q, tag in SETS:
        d = load(D, q, tag)
        K = np.bincount(d["ty"], minlength=d["T"]); K = K[K > 0]
        f1, f2 = (K == 1).sum(), (K == 2).sum()
        print(f"S0 {q}{tag}: N_ref {len(K)}, singletons {f1} ({f1 / len(K):.0%}), doubletons {f2}, "
              f"K<=5 {(K <= 5).mean():.0%}, top type {K.max()} ({K.max() / K.sum():.0%} of items), "
              f"Var(log K) {np.log(K).var():.2f}, Chao1 on the pool {len(K) + f1 * f1 / (2 * max(f2, 1)):.0f}",
              flush=True)
    t1 = [(q, t, B, r, 7 + k) for k, (q, t, B, r) in
          enumerate((q, t, B, r) for q, t in SETS for B in BUD for r in R2S)]
    t2 = [(q, t, B, r, 9 + k) for k, (q, t, B, r) in
          enumerate((q, t, B, r) for q, t in SETS for B in BUD for r in RHOS)]
    r1 = Parallel(n_jobs=8, backend="multiprocessing")(delayed(s1)(*a) for a in t1)
    r2 = Parallel(n_jobs=8, backend="multiprocessing")(delayed(s2)(*a) for a in t2)
    json.dump({"s1": r1, "s2": r2}, open(Path(__file__).with_name("how_much_z.json"), "w"))
    for name, res, lab in (("S1 Z = log K + noise; mean (median) of estimate / N_ref", r1, "R2"),
                           ("S2 Chapman with decorrelated lists; mean (median)", r2, "rho")):
        print("\n" + name)
        for q, tag in SETS:
            for B in BUD:
                row = [x for x in res if x[0] == q and x[1] == tag and x[2] == B]
                print(f"  {q}{tag} B={B:5d}  " + "  ".join(f"{lab}={x[3]:g}: {x[4]:.2f}({x[5]:.2f})" for x in row))
