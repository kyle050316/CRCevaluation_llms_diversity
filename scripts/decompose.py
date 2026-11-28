"""Is the IPW curve off because of training or because Z lacks information? (CPU only)

Population = reference types (seen in the pool of M calls), f_i = K_i / M. A sub-run of budget B has
two lists of m = B/2 calls; capture per list c_i = 1 - (1 - f_i)^m, seen at all pi_i = 1 - (1 - c_i)^2.

(1) "Perfect training" limit for a given Z. With unlimited data and a model that fits, the two-list
    softmax converges to q1 = E[c|Z]/E[pi|Z], q12 = E[c^2|Z]/E[pi|Z], so
        pi_lim(Z) = E[c^2|Z] E[pi|Z] / E[c|Z]^2       and   E[N_hat] = sum_i pi_i / pi_lim(Z_i).
    The conditional means are cross-fitted (5 folds over types) with a linear model and with
    k-nearest neighbours (k = 5). Any remaining bias is due to Z alone (within-Z heterogeneity).
    No Z: pi_lim = E[c^2] E[pi] / E[c]^2, the Chapman limit N / (1 + CV^2).
(2) Actual training on 50 random sub-runs: the current linear 3-class softmax vs the same softmax on
    a cubic-spline basis of each feature (4 knots), both C = 1, fixed in advance.
Also: cross-validated R^2 of log f on Z (linear and kNN), i.e. how much frequency information Z has.
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

FEATS = ["familiarity", "specialization", "combination", "specificity"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--model", default="qwen3-4b")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--tags", default="_thr12,_thr08")
ap.add_argument("--budgets", default="100,200,400,800")
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--out", default=None)
a = ap.parse_args()
D = Path(a.data)
rng = np.random.default_rng(21)


def cv_pred(X, y, kind):
    est = make_pipeline(StandardScaler(), LinearRegression() if kind == "linear"
                        else KNeighborsRegressor(n_neighbors=min(5, len(y) - 1)))
    return cross_val_predict(est, X, y, cv=KFold(5, shuffle=True, random_state=0))


def ipw(RA, RB, X, O, spline=False):
    y = np.where((RA == 1) & (RB == 1), 2, np.where(RA == 1, 0, 1))[O]
    if len(np.unique(y)) < 3:
        return None
    steps = [StandardScaler()] + ([SplineTransformer(n_knots=4, degree=3)] if spline else [])
    m = make_pipeline(*steps, LogisticRegression(C=1.0, max_iter=5000))
    u = m.fit(X[O], y).predict_proba(X[O])
    return float(((u[:, 0] + u[:, 2]) * (u[:, 1] + u[:, 2]) / u[:, 2]).sum())


res = []
for q in a.qs.split(","):
    items = [json.loads(l) for l in open(D / f"{q}_items.jsonl")]
    LP = {r["item"]: r for r in map(json.loads, open(D / f"{q}_logprob.jsonl"))}
    for tag in a.tags.split(","):
        rows = [json.loads(l) for l in open(D / f"{q}_types{tag}.jsonl")]
        feat = {r["type_id"]: r for r in map(json.loads, open(D / f"{q}_features{tag}.jsonl"))}
        T = len(feat)
        Z4 = np.array([[(feat[t][k] - 3) / 2 for k in FEATS] for t in range(T)])
        it = [i for i, r in enumerate(rows) if r.get("model", a.model) == a.model
              and int(r.get("batch_size", 1)) == 1 and r["valid"] and r["type_id"] is not None]
        ty = np.array([rows[i]["type_id"] for i in it])
        st = np.array([rows[i]["stream"] for i in it]); ci = np.array([rows[i]["call_index"] for i in it])
        lpi = np.array([[LP[i]["lp_sum"] / LP[i]["n_tok"], LP[i]["lp_sum"]] for i in it])
        M = len({(s, c) for s, c in zip(st, ci)})
        K = np.bincount(ty, minlength=T); ref = K > 0; idx = np.where(ref)[0]
        cnt = np.maximum(K, 1)
        LPpool = np.stack([np.bincount(ty, lpi[:, j], T) for j in range(2)], 1) / cnt[:, None]
        f = K[idx] / M
        Zs = {"none": None, "z4": Z4[idx], "z4lp": np.c_[Z4, LPpool][idx]}
        info = {k: {kind: float(1 - ((np.log(f) - cv_pred(X, np.log(f), kind)) ** 2).sum()
                                / ((np.log(f) - np.log(f).mean()) ** 2).sum())
                    for kind in ("linear", "knn")} for k, X in Zs.items() if X is not None}
        print(f"{q}{tag} {a.model}: M={M} N_ref={len(idx)}  CV R^2 of log f on Z:",
              {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in info.items()}, flush=True)
        streams = ("A1", "A2", "B1", "B2")
        nfull = M // 4
        for B in map(int, a.budgets.split(",")):
            m = B // 2
            c = 1 - (1 - f) ** m
            pi = 1 - (1 - c) ** 2
            r = {"q": q, "mapping": tag, "model": a.model, "B": B, "N_ref": int(len(idx)), "M": M, "info": info}
            for k, X in Zs.items():
                if X is None:
                    lim = (c ** 2).mean() * pi.mean() / c.mean() ** 2
                    r["limit_none"] = float((pi / lim).sum())
                    continue
                for kind in ("linear", "knn"):
                    m1 = np.clip(cv_pred(X, c, kind), 1e-6, 1)
                    m2 = np.maximum(np.clip(cv_pred(X, c ** 2, kind), 1e-12, 1), m1 ** 2)
                    mp = np.clip(cv_pred(X, pi, kind), 1e-6, 1)
                    r[f"limit_{k}_{kind}"] = float((pi / (m2 * mp / m1 ** 2)).sum())
            # (2) actual training on sub-runs
            acc = {k: [] for k in ("obs", "chapman", "z4_linear", "z4_spline", "z4lp_linear", "z4lp_spline")}
            for _ in range(a.reps):
                sel = np.zeros(len(it), bool); side = np.zeros(len(it), int)
                for s in streams:
                    pick = rng.choice(nfull, B // 4, replace=False)
                    mm = (st == s) & np.isin(ci, pick); sel |= mm; side[mm] = 1 if s[0] == "A" else 2
                RA = np.zeros(T, int); RB = np.zeros(T, int)
                RA[ty[side == 1]] = 1; RB[ty[side == 2]] = 1
                O = (RA + RB) > 0
                cs = np.maximum(np.bincount(ty[sel], minlength=T), 1)
                Xl = np.c_[Z4, np.stack([np.bincount(ty[sel], lpi[sel, j], T) for j in range(2)], 1) / cs[:, None]]
                acc["obs"].append(O.sum())
                acc["chapman"].append((RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1)
                for k, X in (("z4", Z4), ("z4lp", Xl)):
                    for kind in ("linear", "spline"):
                        v = ipw(RA, RB, X, O, spline=(kind == "spline"))
                        if v is not None:
                            acc[f"{k}_{kind}"].append(v)
            for k, v in acc.items():
                if v:
                    r[k] = float(np.mean(v)); r[k + "_med"] = float(np.median(v))
            res.append(r)
            fmt = lambda k: f"{r[k] / r['N_ref']:5.2f}" if k in r else "  -  "
            print(f"  B={B:4d} | perfect-training limit: noZ {fmt('limit_none')} z4 {fmt('limit_z4_knn')} "
                  f"z4lp(lin) {fmt('limit_z4lp_linear')} z4lp(knn) {fmt('limit_z4lp_knn')} | actual mean(median): "
                  f"z4 {fmt('z4_linear')} z4lp lin {fmt('z4lp_linear')}({r.get('z4lp_linear_med', 0) / r['N_ref']:4.2f}) "
                  f"spline {fmt('z4lp_spline')}({r.get('z4lp_spline_med', 0) / r['N_ref']:4.2f})", flush=True)
out = a.out or str(D / f"decompose_{a.model}.json")
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
