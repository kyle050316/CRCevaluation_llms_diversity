"""Estimators for the pilot (one model, one question, one replicate).

Methods (user's revised set):
  two_list   : |A u B|, no correction
  chapman    : (a+1)(b+1)/(c+1) - 1 on the main lists, no covariate weighting
  knowsum    : N_obs + SGT unseen at t=10, k=8 (k=6,10 sensitivity) on all B calls
  crc_ipw    : sum_{observed} 1/pi_hat(Z), pi_hat = q12/(q1 q2) from a 3-class softmax on Z
               (a) protocol: panel cross-fit (A1,B1)<->(A2,B2), averaged
               (b) no split on the main lists A=A1+A2, B=B1+B2 (diagnostic)
"""
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binom, chi2
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).resolve().parent.parent / "data"
FEATS = ["familiarity", "specialization", "combination", "specificity"]

ap = argparse.ArgumentParser()
ap.add_argument("--q", required=True)
ap.add_argument("--C", type=float, default=1.0)
ap.add_argument("--types", default="", help="suffix, e.g. _recheck")
ap.add_argument("--data", default=None, help="data directory (default ./data)")
ap.add_argument("--model", default=None, help="restrict to one model in a pooled mapping")
ap.add_argument("--b", type=int, default=1, help="requested items per call; prefix = B/(4b) calls")
a = ap.parse_args()
if a.data:
    DATA = Path(a.data).resolve()

rows = [json.loads(l) for l in open(DATA / f"{a.q}_types{a.types}.jsonl")]
if a.model:
    rows = [r for r in rows if r.get("model") == a.model and int(r.get("batch_size", 1)) == a.b]
ffile = DATA / f"{a.q}_features{a.types}.jsonl"
if not ffile.exists():
    ffile = DATA / f"{a.q}_features.jsonl"
feat = {r["type_id"]: r for r in map(json.loads, open(ffile))}
T = len(feat)
Z = np.array([[(feat[t][k] - 3) / 2 for k in FEATS] for t in range(T)])


def counts(stream, n):
    c = np.zeros(T, int)
    for r in rows:
        if r["stream"] == stream and r["call_index"] < n and r["valid"]:
            c[r["type_id"]] += 1
    return c


def fit(R1, R2, C):
    O = (R1 + R2) > 0
    y = np.where((R1 == 1) & (R2 == 1), 2, np.where(R1 == 1, 0, 1))[O]
    if len(np.unique(y)) < 3:
        return None
    return LogisticRegression(C=C, max_iter=2000).fit(Z[O], y)


def pi_hat(m, idx):
    u = m.predict_proba(Z[idx])
    q1, q2, q12 = u[:, 0] + u[:, 2], u[:, 1] + u[:, 2], u[:, 2]
    return q12 / (q1 * q2)


def ipw(m, R1, R2):
    O = np.where((R1 + R2) > 0)[0]
    p = pi_hat(m, O)
    return (1 / p).sum(), (1 / np.minimum(p, 1)).sum(), p


def chapman(R1, R2):
    a_, b_, c_ = R1.sum(), R2.sum(), (R1 * R2).sum()
    return (a_ + 1) * (b_ + 1) / (c_ + 1) - 1


def sgt(cnt, t=10.0, k=8):
    f = Counter(cnt[cnt > 0])
    U = sum(-((-t) ** s) * binom.sf(s - 1, k, 1 / (t + 1)) * f.get(s, 0) for s in range(1, k + 1))
    return (cnt > 0).sum() + U


def logloss(m, R1, R2):
    O = (R1 + R2) > 0
    y = np.where((R1 == 1) & (R2 == 1), 2, np.where(R1 == 1, 0, 1))[O]
    P = np.clip(m.predict_proba(Z[O]), 1e-9, 1)
    return -np.log(P[np.arange(len(y)), y]).mean()


obs_max = None
results = []
for B in [1600, 800, 400, 200]:          # B = requested idea slots
    n = B // (4 * a.b)                     # whole calls per stream
    c = {s: counts(s, n) for s in ["A1", "B1", "A2", "B2"]}
    cA, cB = c["A1"] + c["A2"], c["B1"] + c["B2"]
    RA, RB = (cA > 0).astype(int), (cB > 0).astype(int)
    allc = cA + cB
    obs = int(((RA + RB) > 0).sum())
    if obs_max is None:
        obs_max = obs
    out = {"B": B, "valid_items": int(allc.sum()), "two_list": obs,
           "n10": int((RA & (1 - RB)).sum()), "n01": int(((1 - RA) & RB).sum()), "n11": int((RA & RB).sum()),
           "chapman": chapman(RA, RB), "knowsum_k8": sgt(allc), "knowsum_k6": sgt(allc, k=6),
           "knowsum_k10": sgt(allc, k=10)}
    f = Counter(allc[allc > 0])
    out["f1_f2_f3"] = [f.get(1, 0), f.get(2, 0), f.get(3, 0)]
    # (b) no split on main lists
    m = fit(RA, RB, a.C)
    if m is not None:
        raw, cap, p = ipw(m, RA, RB)
        out.update(crc_nosplit=raw, crc_nosplit_capped=cap, nosplit_min_pi=float(p.min()),
                   nosplit_max_w=float((1 / p).max()), nosplit_frac_pi_gt1=float((p > 1).mean()))
    # (a) protocol panel cross-fit
    P = []
    for s1, s2 in [("A1", "B1"), ("A2", "B2")]:
        P.append(((c[s1] > 0).astype(int), (c[s2] > 0).astype(int)))
    est, diag = [], []
    for tr, te in [(0, 1), (1, 0)]:
        m = fit(*P[tr], a.C)
        if m is None:
            break
        raw, cap, p = ipw(m, *P[te])
        m0 = LogisticRegression(C=a.C, max_iter=2000).fit(np.zeros((int(((P[tr][0] + P[tr][1]) > 0).sum()), 1)),
                np.where((P[tr][0] == 1) & (P[tr][1] == 1), 2, np.where(P[tr][0] == 1, 0, 1))[(P[tr][0] + P[tr][1]) > 0])
        ll = logloss(m, *P[te])
        Ote = (P[te][0] + P[te][1]) > 0
        yte = np.where((P[te][0] == 1) & (P[te][1] == 1), 2, np.where(P[te][0] == 1, 0, 1))[Ote]
        P0 = np.clip(m0.predict_proba(np.zeros((Ote.sum(), 1))), 1e-9, 1)
        ll0 = -np.log(P0[np.arange(len(yte)), yte]).mean()
        est.append((raw, cap))
        diag.append({"panel_n11": int((P[te][0] * P[te][1]).sum()), "min_pi": float(p.min()),
                     "max_w": float((1 / p).max()), "logloss_Z": ll, "logloss_intercept": ll0})
    if len(est) == 2:
        out.update(crc_panel=np.mean([e[0] for e in est]), crc_panel_capped=np.mean([e[1] for e in est]),
                   panel_diag=diag, panel_chapman=np.mean([chapman(*P[0]), chapman(*P[1])]))
    # Assumption check: given Z, does panel-1 capture pattern predict panel-2 capture?
    R1p1, R2p1 = P[0]
    O1 = np.where((R1p1 + R2p1) > 0)[0]
    y2 = (((P[1][0] + P[1][1]) > 0).astype(int))[O1]
    both1 = (R1p1 * R2p1)[O1][:, None]
    if 0 < y2.sum() < len(y2):
        l0 = LogisticRegression(penalty=None, max_iter=2000).fit(Z[O1], y2)
        l1 = LogisticRegression(penalty=None, max_iter=2000).fit(np.c_[Z[O1], both1], y2)
        def LL(mm, X):
            pp = np.clip(mm.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
            return (y2 * np.log(pp) + (1 - y2) * np.log(1 - pp)).sum()
        lr = 2 * (LL(l1, np.c_[Z[O1], both1]) - LL(l0, Z[O1]))
        out["cond_indep_test"] = {"coef_both_in_panel1": float(l1.coef_[0, -1]), "LR": float(lr),
                                  "p": float(chi2.sf(lr, 1)),
                                  "P(panel2|panel1=11)": float(y2[both1[:, 0] == 1].mean()),
                                  "P(panel2|panel1=10/01)": float(y2[both1[:, 0] == 0].mean())}
    out["below_obs_at_1600"] = {k: bool(out[k] < obs_max) for k in
                                ["chapman", "knowsum_k8", "crc_nosplit", "crc_panel"] if k in out}
    results.append(out)

# Does Z explain frequency? Spearman of familiarity with total count among observed types
allc = sum(counts(s, 1600 // (4 * a.b)) for s in ["A1", "B1", "A2", "B2"])
obsT = allc > 0
from scipy.stats import spearmanr
sp = {k: float(spearmanr(Z[obsT, j], allc[obsT]).statistic) for j, k in enumerate(FEATS)}
X = Z[obsT]; ylog = np.log(allc[obsT])
beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], ylog, rcond=None)
r2 = 1 - ((ylog - np.c_[np.ones(len(X)), X] @ beta) ** 2).sum() / ((ylog - ylog.mean()) ** 2).sum()
summary = {"question": a.q, "types_total": T, "spearman_feature_vs_count": sp, "R2_logcount_on_Z": float(r2),
           "top10_share": float(np.sort(allc)[::-1][:10].sum() / allc.sum()), "results": results[::-1]}
tag = f"{a.types}_{a.model}_b{a.b}" if a.model else a.types
summary.update(model=a.model, batch_size=a.b)
json.dump(summary, open(DATA / f"{a.q}_estimates{tag}.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=lambda x: round(float(x), 3)))
