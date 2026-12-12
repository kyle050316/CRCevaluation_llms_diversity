"""Experiments A and B on CoDEx-M with the merged LLM list + rule list.

A  several genuinely different models g (KGE families trained in train_kge.py), evaluated with
   - the shared nuisance (one pi-hat for every model; the transferable use), and
   - a nuisance fitted to each model's own hits (target-specific; point estimate only).
B  intervals from the head-entity cluster bootstrap that refits pi in every replicate (boot_fit.py), and their
   coverage over random halves of the head entities (each half has its own truth).

usage: python -I eval_ab.py PKL POP SCORES KGE_DIR FULL_NPZ HALF_NPZ|- OUT_JSON
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402
import zfeat  # noqa: E402

PKL, POP, SCORES, KGE, FULL, HALF, OUT = sys.argv[1:8]
A_, B_ = "llmall", "struct"
items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
n_items = len(items)
y = items.label.values.astype(float)
R1, R2 = items[f"R_{A_}"].values.astype(float), items[f"R_{B_}"].values.astype(float)
obs = (R1 + R2) > 0
heads = items.h.values


# ---------------------------------------------------------------- models g (columns of G, over all items)
def best_threshold(s, lab):
    o = np.argsort(s)
    s, lab = s[o], lab[o]
    cand = np.concatenate([[s[0] - 1], (s[1:] + s[:-1]) / 2, [s[-1] + 1]])
    acc = (lab.sum() - np.concatenate([[0], np.cumsum(lab)])) + np.concatenate([[0], np.cumsum(1 - lab)])
    return cand[int(np.argmax(acc))]


models = {"ComplEx-ssl (g)": items.g.values.astype(float)}
deltas = np.round(np.arange(-4, 4.01, 0.5), 2)
for d in deltas:
    models[f"shift {d:+.1f}"] = (items.s_fwd.values >= items.thr_s_fwd.values + d).astype(float)
kge_info = {}
for f in sorted(glob.glob(f"{KGE}/*_pool_scores.csv")):
    name = os.path.basename(f).replace("_pool_scores.csv", "")
    sc = pd.read_csv(f, dtype={"h": str, "r": str, "t": str})
    va, te = sc[sc.split == "valid"], sc[sc.split == "test"]
    glob_thr = best_threshold(va.score.values, va.label.values.astype(float))
    thr = {r: best_threshold(g_.score.values, g_.label.values.astype(float)) for r, g_ in va.groupby("r")}
    te = te.assign(pred=(te.score.values >= te.r.map(thr).fillna(glob_thr).values).astype(float))
    m = items[["h", "r", "t", "label"]].merge(te[["h", "r", "t", "label", "pred"]], how="left",
                                              on=["h", "r", "t", "label"], validate="one_to_one")
    models[name] = m.pred.fillna(0).values
    info_f = f"{KGE}/{name}_info.json"
    kge_info[name] = json.load(open(info_f)) if os.path.exists(info_f) else {}
    kge_info[name]["tc_accuracy"] = float((models[name] == y).mean())
names = list(models)
KGE_NAMES = ["ComplEx-ssl (g)"] + list(kge_info)
G = np.column_stack([models[k] for k in names])           # n_items x n_models

# ---------------------------------------------------------------- strata for stratified Chapman (fixed)
cnt = pd.Series(items.r.values[obs]).value_counts()
small = set(cnt[cnt < 30].index)
strata = np.array([("_pooled" if x in small else x) for x in items.r.values])
S_LIST = np.unique(strata[obs])

EST_CRC = {"ipw_new": "CRC IPW (enriched Z)", "fb_new": "CRC per-Z fallback (enriched Z)", "dr_new": "CRC full weight (enriched Z)",
           "ipw_old": "CRC IPW (base Z)", "fb_old": "CRC per-Z fallback (base Z)"}
EST_ALL = ["Naive (union)", "Chapman", "Stratified Chapman"] + list(EST_CRC.values())


def chap_factor(n1, n2, n11):
    nu = n1 + n2 - n11
    return ((n1 + 1) * (n2 + 1) / (n11 + 1) - 1) / nu


def estimates(Mall, z, oi):
    """Mall: fits x items multiplicities; z: npz dict; oi: observed item index.  Returns dict est -> (TP, N) arrays
    of shape fits x models, plus D and n (fits x models / fits)."""
    Mo = Mall[:, oi].astype(float)
    Go = G[oi]
    out = {}
    D = Mall.astype(float) @ G
    n = Mall.sum(1).astype(float)
    tp_u = Mo @ Go
    out["Naive (union)"] = (tp_u, np.repeat(Mo.sum(1, keepdims=True), G.shape[1], 1))
    r1, r2 = R1[oi], R2[oi]
    f = chap_factor(Mo @ r1, Mo @ r2, Mo @ (r1 * r2))[:, None]
    out["Chapman"] = (f * tp_u, f * Mo.sum(1, keepdims=True))
    tp_s, N_s = np.zeros_like(tp_u), np.zeros((len(Mo), 1))
    so = strata[oi]
    for s_ in S_LIST:
        k = so == s_
        Mk = Mo[:, k]
        fs = chap_factor(Mk @ r1[k], Mk @ r2[k], Mk @ (r1[k] * r2[k]))[:, None]
        fs = np.nan_to_num(fs, nan=1.0)
        tp_s += fs * (Mk @ Go[k])
        N_s += fs * Mk.sum(1, keepdims=True)
    out["Stratified Chapman"] = (tp_s, np.repeat(N_s, G.shape[1], 1))
    for key, lab in EST_CRC.items():
        W = np.nan_to_num(z[key].astype(float)) * Mo
        out[lab] = (W @ Go, np.repeat(W.sum(1, keepdims=True), G.shape[1], 1))
    return out, D, n


def metrics(tp, N, D, n):
    return dict(precision=100 * tp / D, recall=100 * tp / N, accuracy=100 * (1 - (D + N - 2 * tp) / n[:, None]))


TP_t = G.T @ y
truth = dict(precision=100 * TP_t / G.sum(0), recall=100 * TP_t / y.sum(),
             accuracy=100 * (1 - (G.sum(0) + y.sum() - 2 * TP_t) / n_items))

# ---------------------------------------------------------------- B (full data): bootstrap intervals
zf = dict(np.load(FULL))
oi = zf["obs_index"]
assert np.array_equal(oi, np.flatnonzero(obs))
Mall = zf["mult_head"].astype(np.int64)[:, zf["head_codes"]]
est, D, n = estimates(Mall, zf, oi)
res_full = []
for e in EST_ALL:
    mt = metrics(*est[e], D, n)
    for met, arr in mt.items():
        pt, bs = arr[0], arr[1:]
        lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
        se = np.nanstd(bs, 0)
        for j, mdl in enumerate(names):
            res_full.append(dict(estimator=e, metric=met, model=mdl, truth=truth[met][j], est=pt[j], boot_se=se[j],
                                 lo=lo[j], hi=hi[j], cover=bool(lo[j] <= truth[met][j] <= hi[j]),
                                 n_lo=pt[j] - 1.96 * se[j], n_hi=pt[j] + 1.96 * se[j],
                                 n_cover=bool(abs(pt[j] - truth[met][j]) <= 1.96 * se[j])))
full_df = pd.DataFrame(res_full)

# linearized SE for the default g at full data (rep 0 weights), for comparison
lin = {}
g0 = models["ComplEx-ssl (g)"]
for key, lab in EST_CRC.items():
    w = np.zeros(n_items)
    w[oi] = np.nan_to_num(zf[key][0].astype(float))
    lin[lab] = dict(precision=100 * crc.cluster_se_ratio(w * g0, g0, heads)[1],
                    recall=100 * crc.cluster_se_ratio(w * g0, w, heads)[1],
                    accuracy=100 * crc.cluster_se_total(w - 2 * w * g0, heads)[1] / n_items)

# ---------------------------------------------------------------- A: target-specific nuisance per model (point)
X_old, X_new, _ = zfeat.build(items, A_, B_, POP, SCORES)
pattern = np.where((R1 * R2) == 1, 2, np.where(R1 == 1, 0, 1))
target = {}
for mdl in KGE_NAMES:
    gm = models[mdl] == 1
    s = crc.crossfit_q(X_new, pattern, heads, obs & gm, obs & gm, 5, C="cv", seed=0)
    hit = obs & gm
    wt = crc.weights(R1[hit], R2[hit], s[hit])
    tp = wt["ipw"].sum()
    target[mdl] = dict(precision=100 * tp / gm.sum(), TP=float(tp))

# ---------------------------------------------------------------- B (halves): coverage
half_rows = []
if HALF != "-":
    zh = dict(np.load(HALF))
    assert np.array_equal(zh["obs_index"], oi)
    hc = zh["head_codes"]
    for k in np.unique(zh["half"]):
        rows = np.flatnonzero(zh["half"] == k)
        zk = {e: zh[e][rows] for e in EST_CRC}
        Mk = zh["mult_head"][rows].astype(np.int64)[:, hc]
        estk, Dk, nk = estimates(Mk, zk, oi)
        base = Mk[0].astype(float)
        inh = base > 0
        TPk = (base * y) @ G
        tr_k = dict(precision=100 * TPk / (base @ G), recall=100 * TPk / (base @ y),
                    accuracy=100 * (1 - ((base @ G) + (base @ y) - 2 * TPk) / base.sum()))
        for e in EST_ALL:
            mt = metrics(*estk[e], Dk, nk)
            lin_k = {}
            if e in EST_CRC.values():
                key = [kk for kk, v in EST_CRC.items() if v == e][0]
                w = np.zeros(n_items)
                w[oi] = np.nan_to_num(zk[key][0].astype(float))
                for j, mdl in enumerate(KGE_NAMES):
                    gm = models[mdl]
                    lin_k[mdl] = 100 * crc.cluster_se_ratio((w * gm)[inh], gm[inh], heads[inh])[1]
            for met, arr in mt.items():
                pt, bs = arr[0], arr[1:]
                lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
                se = np.nanstd(bs, 0)
                for j, mdl in enumerate(names):
                    if mdl not in KGE_NAMES:
                        continue
                    t_ = tr_k[met][j]
                    row = dict(half=int(k), estimator=e, metric=met, model=mdl, truth=t_, est=pt[j], err=pt[j] - t_,
                               cover=bool(lo[j] <= t_ <= hi[j]), n_cover=bool(abs(pt[j] - t_) <= 1.96 * se[j]),
                               boot_se=se[j])
                    if met == "precision" and mdl in lin_k:
                        row["lin_cover"] = bool(abs(pt[j] - t_) <= 1.96 * lin_k[mdl])
                    half_rows.append(row)
half_df = pd.DataFrame(half_rows)

# ---------------------------------------------------------------- summaries
pd.set_option("display.width", 250)
d0 = full_df[full_df.model == "ComplEx-ssl (g)"]
print("== default g, bootstrap (1000 reps, refit pi) ==")
print(d0.pivot_table(index="estimator", columns="metric", values=["est", "lo", "hi", "boot_se"]).round(2)
      .reindex(EST_ALL).to_string())
print("linearized SE:", {k: {m: round(v, 2) for m, v in d.items()} for k, d in lin.items()})

kge = full_df[full_df.model.isin(KGE_NAMES)]
print("\n== models (shared nuisance) ==")
print(kge[kge.metric == "precision"].pivot_table(index="model", columns="estimator", values="est")
      .reindex(columns=EST_ALL).round(1).assign(truth=kge[kge.metric == "precision"].groupby("model").truth.first())
      .assign(target_ipw=pd.Series({k: v["precision"] for k, v in target.items()})).to_string())
summ = {}
for e in EST_ALL:
    s_ = {}
    for met in ["precision", "recall", "accuracy"]:
        q = kge[(kge.estimator == e) & (kge.metric == met)]
        s_[met] = dict(MAE=float((q.est - q.truth).abs().mean()), bias=float((q.est - q.truth).mean()),
                       cover=float(q.cover.mean()), tau=float(kendalltau(q.est, q.truth)[0]))
    summ[e] = s_
tq = kge[(kge.estimator == "CRC IPW (enriched Z)") & (kge.metric == "precision")].set_index("model")
tgt = pd.Series({k: v["precision"] for k, v in target.items()})
summ["CRC IPW (enriched Z, per-model fit)"] = {"precision": dict(
    MAE=float((tgt - tq.truth.reindex(tgt.index)).abs().mean()),
    bias=float((tgt - tq.truth.reindex(tgt.index)).mean()),
    tau=float(kendalltau(tgt, tq.truth.reindex(tgt.index))[0]))}
print(pd.DataFrame({e: {f"{m}_{k}": v for m, d in s.items() for k, v in d.items()} for e, s in summ.items()}).T
      .round(3).to_string())
cov = {}
if len(half_df):
    for (e, met, grp), q in half_df.assign(grp=np.where(half_df.model == "ComplEx-ssl (g)", "g", "kge")) \
            .groupby(["estimator", "metric", "grp"]):
        cov[f"{e}|{met}|{grp}"] = dict(bias=float(q.err.mean()), RMSE=float(np.sqrt((q.err ** 2).mean())),
                                       cover_pct=float(q.cover.mean()), cover_norm=float(q.n_cover.mean()),
                                       cover_lin=float(q.lin_cover.mean()) if "lin_cover" in q and
                                       q.lin_cover.notna().any() else None, n=int(len(q)))
    cv = pd.DataFrame(cov).T
    print("\n== coverage over halves ==")
    print(cv[[i.split("|")[1] == "precision" for i in cv.index]].round(3).to_string())
json.dump(dict(models=names, kge_info=kge_info, truth={k: list(map(float, v)) for k, v in truth.items()},
               full=full_df.to_dict("records"), linearized_se=lin, target=target, summary_models=summ, coverage=cov,
               halves=half_df.to_dict("records")),
          open(OUT, "w"), indent=1, default=float)
