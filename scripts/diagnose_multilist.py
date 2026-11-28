"""Multiple-list capture-recapture check (method: docs/multilist_method.md). CPU only, no API calls.

World (as diagnose_mech.py): a sub-run draws B calls independently, with replacement, from one pool. The same B
calls are split into K exchangeable lists of m = B/K calls for every K, so all K see identical data.
Truth: N_ref = types the pool contains; D(tB) = sum over pool types of 1 - (1 - p_i)^(tB).

Per K (2, 4, 10, 20 and B, i.e. one call per list):
  J2, J3     S-DRK without X: Dulce Rubio & Kennedy identification (no highest-order interaction among J lists,
             given X, among types missed by the other lists), pooled over exchangeable lists:
             log O_J = sum_{r=1..J} (-1)^(r+1) C(J,r) [log q_(r) - log C(K,r)],  N_hat = sum_obs (1 + O_J)
             J2 without X = Chao (1987) for K occasions; K = 2 is the current two-list estimator's form.
  J2x, J3x   the same with X: multinomial logistic Q(R = r | X), classes 1..J and "> J";
             X = core-sentence log-prob and mode similarity of ONE random observed item per type (no count leakage)
  J3hyb      (added post hoc, after J3x proved unstable in the smoke test) J2x odds times the marginal J3
             correction Phi = J3 / J2 odds without X, i.e. the sensitivity form with delta = log Phi
  chao_bc    n + ((K-1)/K) f1 (f1 - 1) / (2 (f2 + 1))
  jack1      n + ((K-1)/K) f1
  D{t}_*     D_hat(tB) = sum_obs w_t(gamma_hat), w_t(g) = (1 - (1-g)^t)/g, gamma_hat = 1/(1 + O_J), t = 2, 4
Once per sub-run: Chapman (K = 2 split), KnowSum (SGT t = 10, k = 8, all B calls), true-pi IPW, and for the
extrapolation targets: D{t}_knowsum = N_obs + SGT unseen in (t - 1) B more calls (k = 8, binomial smoothing, as
scripts/estimate.py), D2_goodtoulmin = N_obs + f1 - f2 + f3 - ... (abundance counts, unsmoothed).
Population diagnostics per (B, K), from pool frequencies (a check, never an estimator):
  pop_J2, pop_J3   expected-count versions of J2, J3 without X (their bias without sampling noise)
  alpha            the delta that would make J2 exact: log(P0 P2 / P1^2), P_r = mean over types of a^r (1-a)^(K-r)
  proxy            its observable counterpart log(P1 P3 / P2^2) (the J3 correction)
Writes data/qwen_mech/diagnose_multilist_{q}.json.
"""
import argparse, json, sys
from collections import Counter
from math import comb, log
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_big import load
from diagnose_mech import pool

KS = (2, 4, 10, 20, "B")
TS = (2, 4, 11)          # D(tB) horizons; t = 11 is KnowSum's own default (N_obs + SGT at 10x more calls)


def sgt(cnt, t=10.0, k=8):
    """KnowSum baseline, as in scripts/estimate.py: N_obs + smoothed Good-Toulmin unseen at t, k."""
    f = Counter(cnt[cnt > 0])
    U = sum(-((-t) ** s) * binom.sf(s - 1, k, 1 / (t + 1)) * f.get(s, 0) for s in range(1, k + 1))
    return float((cnt > 0).sum() + U)


def log_odds(q, K, J):
    """log O_J(x) from q[r] = Q(R = r | x), r = 1..J, pooled over exchangeable lists."""
    return sum((-1) ** (r + 1) * comb(J, r) * (np.log(np.maximum(q[r], 1e-300)) - log(comb(K, r)))
               for r in range(1, J + 1))


def from_log_odds(lo, n=None):
    """N_hat and D_hat(tB) from per-type (array) or common (scalar, times n types) log odds of being unseen."""
    O = np.exp(np.minimum(lo, 700.0))
    g = 1.0 / (1.0 + O)
    w = {t: (1 - (1 - g) ** t) / g for t in TS}
    if n is None:
        return float(np.sum(1 + O)), {t: float(np.sum(w[t])) for t in TS}
    return float(n * (1 + O)), {t: float(n * w[t]) for t in TS}


def fit_q(X, R, J):
    y = np.minimum(R, J + 1)
    if not all((y == r).any() for r in range(1, J + 1)):
        return None
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)
    P = m.predict_proba(X)
    cls = list(m.classes_)
    return {r: P[:, cls.index(r)] for r in range(1, J + 1)}


def pop_diag(p, m, K):
    """Expected-count diagnostics from the pool frequencies p of the reference types."""
    N = len(p)
    a = 1 - (1 - p) ** m
    P = {r: float(np.mean(a ** r * (1 - a) ** (K - r))) for r in range(0, 4) if r <= K}
    Ef = {r: N * comb(K, r) * P[r] for r in P if r >= 1}
    En = N * (1 - P[0])
    out = {"pop_J2": (En + (K - 1) / (2 * K) * Ef[1] ** 2 / Ef[2]) / N,
           "alpha": log(P[0] * P[2] / P[1] ** 2)}
    if K >= 3:
        out["pop_J3"] = (En + Ef[1] ** 3 * Ef[3] * comb(K, 2) ** 3 / (K ** 3 * comb(K, 3) * Ef[2] ** 3)) / N
        out["proxy"] = log(P[1] * P[3] / P[2] ** 2)
    return out


def task(D, q, tag, pname, B, reps, seed):
    d = load(D, q, tag)
    P = pool(d, pname)
    if len(P) == 0:
        return None
    T, ty, ioc = d["T"], d["ty"], d["item_of_call"]
    p = np.bincount(ty[ioc[P][ioc[P] >= 0]], minlength=T) / len(P)
    ref = p > 0
    Nref = int(ref.sum())
    pi_true = 1 - (1 - p) ** B
    Dtrue = {t: float((1 - (1 - p[ref]) ** (t * B)).sum()) for t in TS}
    Ks = [B if k == "B" else k for k in KS]
    pop = {K: pop_diag(p[ref], B // K, K) for K in Ks}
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
        perm = rng.permutation(len(tv))                       # one random observed item per type
        tt, first = np.unique(tv[perm], return_index=True)
        one = np.full(T, -1)
        one[tt] = it[valid][perm[first]]
        X = feats[one[O]]
        half = pos < B // 2
        RA, RB = np.bincount(tv[half], minlength=T) > 0, np.bincount(tv[~half], minlength=T) > 0
        e = {"obs": n, "true_pi": float((1 / pi_true[O]).sum()), "knowsum": sgt(cnt),
             "chapman": float((RA.sum() + 1) * (RB.sum() + 1) / ((RA & RB).sum() + 1) - 1)}
        fa = np.bincount(cnt[O])                              # abundance frequency counts over all B calls
        for t in TS:                                          # KnowSum for D(tB): N_obs + SGT with (t - 1) B more
            e[f"D{t}_knowsum"] = sgt(cnt, t=t - 1, k=8)
        e["D2_goodtoulmin"] = float(n + sum((-1) ** (r + 1) * fa[r] for r in range(1, len(fa))))
        for K in Ks:
            lid = pos // (B // K)
            R = np.bincount(np.unique(tv * K + lid) // K, minlength=T)[O]
            f = np.bincount(R, minlength=4)
            e[f"chao_bc|{K}"] = n + (K - 1) / K * f[1] * (f[1] - 1) / (2 * (f[2] + 1))
            e[f"jack1|{K}"] = n + (K - 1) / K * f[1]
            for J in (2, 3):
                if J > K:
                    continue
                if all(f[r] > 0 for r in range(1, J + 1)):
                    Nh, Dh = from_log_odds(log_odds({r: f[r] / n for r in range(1, J + 1)}, K, J), n)
                    e[f"J{J}|{K}"] = Nh
                    for t in TS:
                        e[f"D{t}_J{J}|{K}"] = Dh[t]
                qx = fit_q(X, R, J)
                if qx is not None:
                    lox = log_odds(qx, K, J)
                    Nh, Dh = from_log_odds(lox)
                    e[f"J{J}x|{K}"] = Nh
                    for t in TS:
                        e[f"D{t}_J{J}x|{K}"] = Dh[t]
                    if J == 2 and K >= 3 and all(f[r] > 0 for r in (1, 2, 3)):
                        # Added after the smoke test showed J3x unstable (post hoc, labeled as such): X enters only
                        # the J = 2 odds; the third-order correction log(Phi) is the marginal one (no X).
                        phi = (log_odds({r: f[r] / n for r in (1, 2, 3)}, K, 3)
                               - log_odds({r: f[r] / n for r in (1, 2)}, K, 2))
                        Nh, Dh = from_log_odds(lox + phi)
                        e[f"J3hyb|{K}"] = Nh
                        for t in TS:
                            e[f"D{t}_J3hyb|{K}"] = Dh[t]
        for k, v in e.items():
            acc.setdefault(k, []).append(float(v))
    r = {"q": q, "mapping": tag, "pool": pname, "B": B, "N_ref": Nref, "D_true": Dtrue, "reps": reps,
         "pop": {str(K): v for K, v in pop.items()}}
    for k, v in acc.items():
        v = np.array(v)
        r[k] = {"med": float(np.median(v)), "mean": float(v.mean()), "q10": float(np.quantile(v, .1)),
                "q90": float(np.quantile(v, .9)), "n": len(v)}
    return r


def show(r):
    N, B = r["N_ref"], r["B"]
    head = (f"{r['q']}{r['mapping']} {r['pool']:7s} B={B:5d} N={N:4d} chapman={r['chapman']['med'] / N:.2f} "
            f"knowsum={r['knowsum']['med'] / N:.2f} true_pi={r['true_pi']['med'] / N:.2f}")
    lines = [head]
    for K in [k if k != "B" else B for k in KS]:
        s = f"    K={K:5d} "
        for k in ("J2", "J2x", "J3", "J3x", "J3hyb", "chao_bc", "jack1"):
            key = f"{k}|{K}"
            if key in r:
                s += f"{k}={r[key]['med'] / N:.2f}({r[key]['q90'] / N:.1f}) "
        pp = r["pop"][str(K)]
        s += "| pop_J2={:.2f} alpha={:.2f}".format(pp["pop_J2"], pp["alpha"])
        if "pop_J3" in pp:
            s += " pop_J3={:.2f} proxy={:.2f}".format(pp["pop_J3"], pp["proxy"])
        for t in TS:
            key = f"D{t}_J2|{K}"
            if key in r:
                s += f" | D{t}: J2={r[key]['med'] / r['D_true'][t]:.2f} KS={r[f'D{t}_knowsum']['med'] / r['D_true'][t]:.2f}"
                if f"D{t}_J2x|{K}" in r:
                    s += f" J2x={r[f'D{t}_J2x|{K}']['med'] / r['D_true'][t]:.2f}"
        lines.append(s)
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qwen_mech")
    ap.add_argument("--qs", default="q1,q2")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--pools", default="default,dom,per")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    D = str(Path(a.data))
    tasks = [(q, t, pn, int(B)) for q in a.qs.split(",") for t in a.tags.split(",")
             for pn in a.pools.split(",") for B in a.budgets.split(",")]
    res = Parallel(n_jobs=a.jobs, verbose=2, backend="multiprocessing")(
        delayed(task)(D, q, t, pn, B, a.reps if B < 3200 else max(a.reps // 2, 10), 5000 + k)
        for k, (q, t, pn, B) in enumerate(tasks))
    res = [r for r in res if r is not None]
    for q in a.qs.split(","):
        json.dump([r for r in res if r["q"] == q], open(Path(D) / f"diagnose_multilist_{q}.json", "w"), indent=1)
    for r in res:
        print(show(r), flush=True)
    print("done")
