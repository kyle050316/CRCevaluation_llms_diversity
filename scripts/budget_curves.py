"""Budget curves with the full run as reference (CPU only, no API calls).

For each question, mapping and model:b, take the full run (1600 requested slots, B/(4b) calls per
stream) as the reference: N_ref = types observed in all 1600 slots. At a smaller budget B, draw R
random subsets of B/(4b) calls from each stream (calls are i.i.d., so any subset is a valid smaller
run), form A = A1 u A2, B = B1 u B2, and compute
  obs      |A u B|                                  (two lists, no correction)
  chapman  (a+1)(b+1)/(c+1) - 1                      (correction, no weighting)
  ipw      sum_observed 1/pi_hat(Z), no split        (our reweighting)
Gap closed = (estimate - obs) / (N_ref - obs): the share of the types missed at budget B (but seen
in the full run) that the correction makes up. N_ref is a lower bound on the true N, so a value
above 100% is not necessarily wrong.
Diagnostics: AUC of 1 - pi_hat(Z) for telling missed reference types from captured ones (0.5 means
Z cannot tell which types are missing), and the share of missed types that are rare in the full run.
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATS = ["familiarity", "specialization", "combination", "specificity"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--out", default="data/pooled/budget_curves.json")
a = ap.parse_args()
D = Path(a.data)
rng = np.random.default_rng(a.seed)
SPECS = {"q1": ["qwen3-4b:1", "gpt-5.4:1", "gpt-5.4:5", "gpt-5.4:10"], "q2": ["qwen3-4b:1", "gpt-5.4:1"]}
TAGS = ["_adj", "", "_thr12", "_thr08", "_thr05"]
BUDGETS = [100, 200, 400, 800, 1600]


def load(q, tag):
    rows = [json.loads(l) for l in open(D / f"{q}_types{tag}.jsonl")]
    ff = D / f"{q}_features{tag}.jsonl"
    ff = ff if ff.exists() else D / f"{q}_features.jsonl"
    feat = {r["type_id"]: r for r in map(json.loads, open(ff))}
    Z = np.array([[(feat[t][k] - 3) / 2 for k in FEATS] for t in range(len(feat))])
    return rows, Z


def ipw_fit(RA, RB, Z, O, idx):
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    if len(np.unique(y)) < 3:
        return None
    u = LogisticRegression(C=1.0, max_iter=2000).fit(Z[O], y).predict_proba(Z[idx])
    return u[:, 2] / ((u[:, 0] + u[:, 2]) * (u[:, 1] + u[:, 2]))


def ests(RA, RB, Z, ref, Zor):
    O = (RA + RB) > 0
    a_, b_, c_ = RA.sum(), RB.sum(), (RA * RB).sum()
    out = {"obs": int(O.sum()), "n11": int(c_), "chapman": (a_ + 1) * (b_ + 1) / (c_ + 1) - 1}
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    idx = np.where(ref)[0]                         # all reference types, observed or not
    seen = O[idx]
    pi = ipw_fit(RA, RB, Z, O, idx)
    if pi is not None:
        out["ipw"] = float((1 / pi[seen]).sum())
        out["chapman_m"], out["obs_m"] = out["chapman"], out["obs"]   # same reps as ipw
        if 0 < (~seen).sum() < len(idx):
            out["auc_missed"] = float(roc_auc_score(~seen, -pi))
    # Oracle covariate (upper-bound diagnostic, not a usable method): log(1 + count of the type
    # in the held-out calls of the full run), i.e. a frequency signal independent of these lists.
    pio = ipw_fit(RA, RB, Zor, O, idx)
    if pio is not None:
        out["ipw_oracle"] = float((1 / pio[seen]).sum())
        if 0 < (~seen).sum() < len(idx):
            out["auc_missed_oracle"] = float(roc_auc_score(~seen, -pio))
    return out


res = []
for q, specs in SPECS.items():
    for tag in TAGS:
        rows, Z = load(q, tag)
        T = len(Z)
        for spec in specs:
            model, b = spec.split(":"); b = int(b)
            nfull = 1600 // (4 * b)
            # per stream: call_index -> type ids of its valid items
            calls = {s: [[] for _ in range(nfull)] for s in ("A1", "A2", "B1", "B2")}
            for r in rows:
                if (r.get("model") == model and int(r.get("batch_size", 1)) == b and r["valid"]
                        and r["call_index"] < nfull):
                    calls[r["stream"]][r["call_index"]].append(r["type_id"])
            full = np.zeros(T, int)
            for s in calls:
                for c in calls[s]:
                    for t in c:
                        full[t] += 1
            ref = full > 0
            Nref = int(ref.sum())
            for B in BUDGETS:
                n = B // (4 * b)
                if n < 2:
                    continue
                reps = []
                for _ in range(a.reps if B < 1600 else 1):
                    R, sub = {}, np.zeros(T, int)
                    for side, ss in (("A", ("A1", "A2")), ("B", ("B1", "B2"))):
                        v = np.zeros(T, int)
                        for s in ss:
                            for ci in rng.choice(nfull, n, replace=False):
                                v[calls[s][ci]] = 1
                                np.add.at(sub, calls[s][ci], 1)
                        R[side] = v
                    held = full - sub
                    Zor = np.log1p(held)[:, None]
                    Zor = (Zor - Zor[ref].mean()) / (Zor[ref].std() + 1e-9)
                    e = ests(R["A"], R["B"], Z, ref, Zor)
                    miss = ref & ~((R["A"] + R["B"]) > 0)
                    if miss.any():
                        e["missed_rare_share"] = float((full[miss] <= 2).mean())
                    reps.append(e)
                agg = {"q": q, "mapping": tag or "_judge", "model": model, "b": b, "B": 4 * n * b,
                       "N_ref": Nref, "reps": len(reps)}
                for k in ("obs", "chapman", "ipw", "obs_m", "chapman_m", "ipw_oracle", "auc_missed",
                          "auc_missed_oracle", "missed_rare_share"):
                    v = np.array([e[k] for e in reps if k in e])
                    if len(v):
                        agg[k] = float(v.mean()); agg[k + "_q10"] = float(np.quantile(v, .1))
                        agg[k + "_q90"] = float(np.quantile(v, .9)); agg[k + "_n"] = int(len(v))
                gap = Nref - agg["obs"]
                for k in ("chapman", "ipw_oracle"):
                    if k in agg and gap > 0.5:
                        agg[k + "_gap_closed"] = (agg[k] - agg["obs"]) / gap
                if "ipw" in agg and Nref - agg["obs_m"] > 0.5:      # matched reps
                    gm = Nref - agg["obs_m"]
                    agg["ipw_gap_closed"] = (agg["ipw"] - agg["obs_m"]) / gm
                    agg["chapman_m_gap_closed"] = (agg["chapman_m"] - agg["obs_m"]) / gm
                res.append(agg)
            print(f"{q} {tag or '_judge':7s} {spec:11s} N_ref={Nref}", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
