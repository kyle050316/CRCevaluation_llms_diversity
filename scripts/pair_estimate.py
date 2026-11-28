"""Model-pair overlap (protocol §8): N_m, N_n and N_union from the same method, union lists
A = A_m u A_n, B = B_m u B_n; intersection by inclusion-exclusion; J and directed coverage.
Methods: observed two-list, Chapman, IPW (sum 1/pi_hat, 3-class softmax on Z, no split)."""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--q", required=True)
ap.add_argument("--types", default="")
ap.add_argument("--m", required=True, help="model:b, e.g. qwen3-4b:1")
ap.add_argument("--n", required=True, help="model:b, e.g. gpt-5.4:1")
ap.add_argument("--B", type=int, default=1600)
a = ap.parse_args()
D = Path(a.data)
rows = [json.loads(l) for l in open(D / f"{a.q}_types{a.types}.jsonl")]
ff = D / f"{a.q}_features{a.types}.jsonl"
ff = ff if ff.exists() else D / f"{a.q}_features.jsonl"
feat = {r["type_id"]: r for r in map(json.loads, open(ff))}
K = ["familiarity", "specialization", "combination", "specificity"]
T = len(feat)
Z = np.array([[(feat[t][k] - 3) / 2 for k in K] for t in range(T)])


def lists(spec):
    model, b = spec.split(":"); b = int(b); n = a.B // (4 * b)
    R = {}
    for side, streams in (("A", ("A1", "A2")), ("B", ("B1", "B2"))):
        v = np.zeros(T, int)
        for r in rows:
            if (r.get("model") == model and int(r.get("batch_size", 1)) == b and r["valid"]
                    and r["stream"] in streams and r["call_index"] < n):
                v[r["type_id"]] = 1
        R[side] = v
    return R["A"], R["B"]


def est(RA, RB):
    O = (RA + RB) > 0
    a_, b_, c_ = RA.sum(), RB.sum(), (RA * RB).sum()
    out = {"obs": int(O.sum()), "n11": int(c_), "chapman": (a_ + 1) * (b_ + 1) / (c_ + 1) - 1}
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    if len(np.unique(y)) == 3:
        u = LogisticRegression(C=1.0, max_iter=2000).fit(Z[O], y).predict_proba(Z[O])
        q1, q2, q12 = u[:, 0] + u[:, 2], u[:, 1] + u[:, 2], u[:, 2]
        out["ipw"] = float((1 / (q12 / (q1 * q2))).sum())
    return out


Am, Bm = lists(a.m); An, Bn = lists(a.n)
res = {"m": est(Am, Bm), "n": est(An, Bn), "union": est(np.maximum(Am, An), np.maximum(Bm, Bn))}
print(f"{a.q}{a.types}  m={a.m}  n={a.n}  B={a.B}")
Om, On = (Am + Bm) > 0, (An + Bn) > 0
print(f"  observed sets: |m|={Om.sum()} |n|={On.sum()} shared={int((Om & On).sum())} "
      f"J_obs={(Om & On).sum() / (Om | On).sum():.2f}")
for k in ("obs", "chapman", "ipw"):
    if not all(k in res[x] for x in res):
        print(f"  {k}: not estimable"); continue
    Nm, Nn, Nu = res["m"][k], res["n"][k], res["union"][k]
    I = Nm + Nn - Nu
    flag = "" if (max(Nm, Nn) <= Nu <= Nm + Nn) else "  [violates set bounds]"
    print(f"  {k:8s} N_m={Nm:6.1f} N_n={Nn:6.1f} N_union={Nu:6.1f} I={I:6.1f} J={I/Nu:5.2f} "
          f"C(n|m)={I/Nm:5.2f} C(m|n)={I/Nn:5.2f}{flag}")
