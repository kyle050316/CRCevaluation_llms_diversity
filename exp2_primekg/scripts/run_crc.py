"""Step 6: CRC estimates of builder precision / recall against the exact PrimeKG truth.

For a pair of lists (A, B) and a version
  ideal : lists keep only pairs in T (the paper's setting: lists contain true facts only)
  real  : lists unfiltered; list precision by pattern from a random audit sample of 200 per pattern ("lp"),
          or by pattern and Z ("lpz", logistic regression on the audit sample)
pool = A ∪ B, pattern 0 = A only, 1 = B only, 2 = both. For builder M:
  TP_hat = sum_{f in M ∩ pool} w(f),  precision = TP_hat / |M|,  N_hat = sum_{f in pool} w(f),  recall = TP_hat / N_hat.
Truth: precision = |M ∩ T| / |M|, recall = |M ∩ T| / |T|.
Clusters for cross-fitting and the bootstrap are drugs.

usage: python -I run_crc.py --lists A,B[;C,D...] [--version ideal|real|both] [--boot 200] [--tag NAME]
list names: BX (PubTator3 treat >= 1), BX3 (>= 3), BXold (first treat PMID < 15M), or a file stem in work/lists/
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
PI_MIN = 0.05
_CACHE = {}


# ---------- data ----------
def truth():
    if "truth" not in _CACHE:
        tr = json.load(open(ROOT / "work/truth.json"))
        _CACHE["truth"] = {"T": {tuple(p) for p in tr["T"]}, "OFF": {tuple(p) for p in tr["OFF"]},
                           "NEG": {tuple(p) for p in tr["NEG"]}, "drugs": set(tr["drugs"]),
                           "dis": set(tr["disease_universe"])}
    return _CACHE["truth"]


def pubtator():
    if "pt" not in _CACHE:
        _CACHE["pt"] = pd.read_parquet(ROOT / "work/pubtator_pairs.parquet").set_index(["drug", "dis"])
    return _CACHE["pt"]


def clean(pairs):
    t = truth()
    return {p for p in pairs if p[0] in t["drugs"] and p[1] in t["dis"] and p not in t["OFF"]}


def load_set(name):
    pt = pubtator().reset_index()
    if name == "BX":
        s = pt[pt.treat >= 1]
    elif name == "BX3":
        s = pt[pt.treat >= 3]
    elif name == "BXold":
        s = pt[(pt.treat >= 1) & (pt.first_treat_pmid < 15_000_000)]
    else:
        for d in ["lists", "builders"]:
            p = ROOT / f"work/{d}/{name}.json"
            if p.exists():
                return clean(map(tuple, json.load(open(p))["pairs"]))
        raise FileNotFoundError(name)
    return clean(zip(s.drug, s.dis))


# ---------- features ----------
def mesh_cats():
    if "cats" not in _CACHE:
        import re
        cats = {}
        cur, ui = [], None
        for line in open(ROOT / "raw/mapping/d2025.bin", encoding="utf-8", errors="replace"):
            if line.startswith("*NEWRECORD"):
                if ui:
                    cats[ui] = cur
                cur, ui = [], None
            elif line.startswith("MN = "):
                cur.append(line[5:].strip())
            elif line.startswith("UI = "):
                ui = line[5:].strip()
        if ui:
            cats[ui] = cur
        _CACHE["cats"] = cats
    return _CACHE["cats"]


CATS = [f"C{i:02d}" for i in range(1, 27)] + ["F03"]
PROBES = []  # set from --probes, e.g. ["qwen7", "llama8"]


def probe_scores(name):
    key = "probe_" + name
    if key not in _CACHE:
        sc = {}
        for l in open(ROOT / f"work/probe_{name}.jsonl"):
            r = json.loads(l)
            d, u = r["qid"].split("|")
            sc[(d, u)] = r["score"]
        _CACHE[key] = sc
    return _CACHE[key]


def node_feats():
    if "nf" not in _CACHE:
        deg = pd.read_csv(ROOT / "work/node_degree.csv", dtype={"id": str})
        # Only features obtainable without the truth: DrugBank targets / interactions, SIDER side effects,
        # disease genes, HPO phenotypes, Mondo hierarchy. Contraindication counts were dropped (2026-11-29): they come
        # from DrugCentral, the same source as the truth (indications).
        keep_drug = ["drug_protein", "drug_effect", "drug_drug"]
        keep_dis = ["disease_protein", "disease_phenotype_positive", "disease_disease"]
        dd = deg[deg.type == "drug"].pivot_table(index="id", columns="relation", values="n", aggfunc="sum").reindex(
            columns=keep_drug).fillna(0)
        ds = deg[deg.type == "disease"].pivot_table(index="id", columns="relation", values="n", aggfunc="sum").reindex(
            columns=keep_dis).fillna(0)
        dm = json.load(open(ROOT / "work/disease_map.json"))
        rows = []
        for node, uis in dm.items():
            if node in ds.index:
                for u in uis:
                    rows.append([u] + ds.loc[node].tolist())
        dsu = pd.DataFrame(rows, columns=["ui"] + keep_dis).groupby("ui").max() if rows else pd.DataFrame(columns=keep_dis)
        dp = pd.read_csv(ROOT / "work/drug_pmids.csv").set_index("drug").n_pmid
        sp = pd.read_csv(ROOT / "work/dis_pmids.csv").set_index("dis").n_pmid
        _CACHE["nf"] = (dd, dsu, dp, sp)
    return _CACHE["nf"]


def featurize(pairs, pair_lit=True):
    """label-free Z for a list of (drug, ui) pairs; returns X (standardised), grp (main MeSH category), names.
    pair_lit=False drops the pair-level PubTator counts: when a PubTator list is one of the two lists those counts
    decide its capture exactly (P(capture | Z) = 0 or 1), which breaks positivity."""
    pt = pubtator()
    dd, dsu, dp, sp = node_feats()
    cats = mesh_cats()
    idx = pd.MultiIndex.from_tuples(pairs, names=["drug", "dis"])
    P = pt.reindex(idx)
    cols = {}
    if pair_lit:
        for c in ["treat", "any", "cause", "associate", "negative_correlate", "positive_correlate", "prevent"]:
            if c in P.columns:
                cols["lit_" + c] = np.log1p(P[c].fillna(0).values)
        fp = P["first_treat_pmid"].values
        cols["lit_has_treat"] = (~np.isnan(fp)).astype(float)
        cols["lit_first_treat"] = np.where(np.isnan(fp), 0, np.log10(np.nan_to_num(fp, nan=1.0)))
    drugs = [p[0] for p in pairs]; dis = [p[1] for p in pairs]
    for pr in PROBES:
        sc = probe_scores(pr)
        v = np.array([sc.get(p, np.nan) for p in pairs])
        miss = np.isnan(v)
        v[miss] = np.nanmin(v) if (~miss).any() else 0.0
        cols[f"probe_{pr}"] = v
        cols[f"probe_{pr}_pos"] = (v > 0).astype(float)
    for c in dd.columns:
        cols["drug_" + c] = np.log1p(dd[c].reindex(drugs).fillna(0).values)
    cols["drug_pmids"] = np.log1p(dp.reindex(drugs).fillna(0).values)
    for c in dsu.columns:
        cols["dis_" + c] = np.log1p(dsu[c].reindex(dis).fillna(0).values.astype(float))
    cols["dis_pmids"] = np.log1p(sp.reindex(dis).fillna(0).values)
    grp = []
    for c in CATS:
        cols["g_" + c] = np.array([float(any(t.startswith(c) for t in cats.get(u, []))) for u in dis])
    for u in dis:
        tops = [t[:3] for t in cats.get(u, [])]
        grp.append(next((CATS.index(t) for t in tops if t in CATS), len(CATS)))
    names = list(cols)
    X = np.column_stack([cols[n] for n in names]).astype(float)
    cont = [i for i, n in enumerate(names) if not n.startswith("g_") and n != "lit_has_treat" and not n.endswith("_pos")]
    mu, sd = X[:, cont].mean(0), X[:, cont].std(0) + 1e-9
    X[:, cont] = (X[:, cont] - mu) / sd
    return X, np.array(grp), names


# ---------- estimation ----------
def fit_pattern(X, y, clu, sw=None, n_rep=5, seed=0, C=0.5):
    us = np.unique(clu)
    rng = np.random.default_rng(seed)
    S = np.zeros((len(y), 3))
    for _ in range(n_rep):
        half = set(rng.permutation(us)[: len(us) // 2])
        te_mask = np.array([c in half for c in clu])
        for te in (te_mask, ~te_mask):
            clf = LogisticRegression(C=C, max_iter=3000)
            clf.fit(X[~te], y[~te], sample_weight=None if sw is None else sw[~te])
            pr = clf.predict_proba(X[te])
            full = np.zeros((te.sum(), 3)); full[:, clf.classes_] = pr
            S[te] += full
    S /= n_rep
    q1, q2, q12 = S[:, 0] + S[:, 2], S[:, 1] + S[:, 2], S[:, 2]
    pi = np.clip(q12 / np.maximum(q1 * q2, 1e-12), PI_MIN, 1.0)
    return pi, q1, q2, q12, S


def chapman_pi(pat, grp=None):
    def one(p):
        n1, n2, m = (p != 1).sum(), (p != 0).sum(), (p == 2).sum()
        N = (n1 + 1) * (n2 + 1) / (m + 1) - 1
        return min(1.0, max(PI_MIN, len(p) / N)) if N > 0 else 1.0
    if grp is None:
        return np.full(len(pat), one(pat))
    out = np.zeros(len(pat))
    for g in np.unique(grp):
        k = grp == g
        out[k] = one(pat[k])
    return out


def estimate_all(pat, X, clu, grp, hit, nM, pt, gcols, n_rep=5, seed=0):
    Xh = np.column_stack([X, hit, hit[:, None] * X[:, gcols]])
    pi_s, q1, q2, q12, S = fit_pattern(X, pat, clu, n_rep=n_rep, seed=seed)
    pi_h, *_ = fit_pattern(Xh, pat, clu, n_rep=n_rep, seed=seed)
    W = {"union": np.ones(len(pat)), "chapman": 1 / chapman_pi(pat), "chapman_grp": 1 / chapman_pi(pat, grp),
         "ipw": 1 / pi_s, "ipw_h": 1 / pi_h}
    r1 = (pat != 1).astype(float); r2 = (pat != 0).astype(float)
    W["full_w"] = (1 / pi_s) * (r1 / q1 + r2 / q2 - r1 * r2 / np.maximum(q12, 1e-12))
    for tag, p in pt.items():  # list-error corrections
        pi_lp, *_ = fit_pattern(X, pat, clu, sw=p, n_rep=n_rep, seed=seed)
        pi_hlp, *_ = fit_pattern(Xh, pat, clu, sw=p, n_rep=n_rep, seed=seed)
        W[f"union_{tag}"] = p
        W[f"ipw_{tag}"] = p / pi_lp
        W[f"ipw_h_{tag}"] = p / pi_hlp
    out = {}
    for k, w in W.items():
        tp = float(np.sum(w[hit == 1])); N = float(np.sum(w))
        out[k] = {"prec": tp / nM, "rec": tp / N if N > 0 else np.nan, "TP": tp, "N": N}
    out["_balance"] = {"obs": (np.bincount(pat[hit == 1], minlength=3) / max(hit.sum(), 1)).tolist(),
                       "exp": S[hit == 1].mean(axis=0).tolist() if hit.sum() else [np.nan] * 3}
    return out


def list_error_weights(pairs, pat, X, version, seed=0, n_audit=200):
    """p_true per pool fact. ideal: all 1. real: 'lp' by pattern, 'lpz' by pattern and Z, from an audit sample."""
    if version == "ideal":
        return {}, {}
    T = truth()["T"]
    y = np.array([p in T for p in pairs]).astype(float)
    rng = np.random.default_rng(seed)
    lp, lpz, info = np.zeros(len(pat)), np.zeros(len(pat)), {}
    for k in range(3):
        ii = np.where(pat == k)[0]
        if len(ii) == 0:
            continue
        aud = rng.choice(ii, size=min(n_audit, len(ii)), replace=False)
        lp[ii] = y[aud].mean()
        info[k] = {"n": int(len(ii)), "audit_mean": float(y[aud].mean()), "true_mean": float(y[ii].mean())}
        if 0 < y[aud].sum() < len(aud):
            clf = LogisticRegression(C=0.5, max_iter=3000).fit(X[aud], y[aud])
            lpz[ii] = clf.predict_proba(X[ii])[:, 1]
        else:
            lpz[ii] = y[aud].mean()
    return {"lp": lp, "lpz": lpz}, info


def or_given_z(A, B, pair_lit=True):
    """validation-only diagnostic: odds ratio of capture by A given capture by B and Z, among true facts T"""
    T = sorted(truth()["T"])
    X, _, _ = featurize(T, pair_lit)
    ra = np.array([p in A for p in T]).astype(float)
    rb = np.array([p in B for p in T]).astype(float)
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(np.column_stack([rb, X]), ra)
    return float(np.exp(clf.coef_[0][0])), float(ra.mean()), float(rb.mean())


def run_setting(args):
    a, b, version, builders, n_boot, probes = args
    PROBES[:] = probes
    T = truth()["T"]
    A, B = load_set(a), load_set(b)
    if version == "ideal":
        A, B = A & T, B & T
    pool = sorted(A | B)
    pat = np.array([0 if (p in A and p not in B) else 1 if (p in B and p not in A) else 2 for p in pool])
    pair_lit = not (a.startswith("BX") or b.startswith("BX"))
    X, grp, names = featurize(pool, pair_lit)
    gcols = [i for i, n in enumerate(names) if n.startswith("g_")]
    clu = np.array([p[0] for p in pool])
    pt, lp_info = list_error_weights(pool, pat, X, version)
    cov = {"A_cov": len(A & T) / len(T), "B_cov": len(B & T) / len(T), "A_prec": len(A & T) / max(len(A), 1),
           "B_prec": len(B & T) / max(len(B), 1), "pool": len(pool), "pool_true": len(set(pool) & T),
           "patterns": np.bincount(pat, minlength=3).tolist()}
    orz, _, _ = or_given_z(A, B, pair_lit)
    cov["OR_given_Z_on_T"] = orz
    rows, bal = [], {}
    udrugs = np.unique(clu)
    idx_by_drug = {d: np.where(clu == d)[0] for d in udrugs}
    for bn in builders:
        M = load_set(bn)
        hit = np.array([p in M for p in pool]).astype(float)
        nM = len(M)
        tp_true = len(M & T)
        tr_prec, tr_rec = tp_true / nM, tp_true / len(T)
        est = estimate_all(pat, X, clu, grp, hit, nM, pt, gcols)
        Mdrug = pd.Series([p[0] for p in M]).value_counts()
        boots = {k: [] for k in est if not k.startswith("_")}
        rng = np.random.default_rng(1)
        all_drugs = np.array(sorted(truth()["drugs"]))
        for bi in range(n_boot):
            ds = rng.choice(all_drugs, size=len(all_drugs), replace=True)
            ii, cl = [], []
            for j, d in enumerate(ds):
                if d in idx_by_drug:
                    ii.append(idx_by_drug[d]); cl.append(np.full(len(idx_by_drug[d]), j))
            ii = np.concatenate(ii); cl = np.concatenate(cl)
            nMb = float(Mdrug.reindex(ds).fillna(0).sum())
            ptb = {k: v[ii] for k, v in pt.items()}
            e = estimate_all(pat[ii], X[ii], cl, grp[ii], hit[ii], nMb, ptb, gcols, n_rep=1, seed=bi)
            for k in boots:
                boots[k].append(e[k]["prec"])
        nh = hit.sum()
        obs = np.array(est["_balance"]["obs"]) * nh
        ex = np.array(est["_balance"]["exp"]); ex = ex / ex.sum() * nh
        okk = ex > 0
        bal[bn] = {"obs": est["_balance"]["obs"], "exp": est["_balance"]["exp"],
                   "p": float(chisquare(obs[okk], ex[okk] * obs[okk].sum() / ex[okk].sum()).pvalue) if nh > 0 else np.nan}
        for k, v in est.items():
            if k.startswith("_"):
                continue
            lo, hi = (np.percentile(boots[k], [2.5, 97.5]) if n_boot else (np.nan, np.nan))
            rows.append({"A": a, "B": b, "version": version, "builder": bn, "estimator": k, "prec": v["prec"],
                         "ci_lo": lo, "ci_hi": hi, "truth": tr_prec, "err": v["prec"] - tr_prec,
                         "covers": bool(lo <= tr_prec <= hi) if n_boot else None, "rec": v["rec"],
                         "rec_truth": tr_rec, "N": v["N"], "N_truth": len(T), "nM": nM,
                         "M_in_pool": int(nh), "M_true_outside_pool": tp_true - len(M & set(pool) & T)})
    return {"rows": rows, "balance": bal, "coverage": cov, "list_precision": lp_info, "Z": names,
            "setting": f"{a}|{b}|{version}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--builders", required=True)
    ap.add_argument("--version", default="both")
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="crc")
    ap.add_argument("--probes", default="")
    a = ap.parse_args()
    builders = a.builders.split(",")
    vers = ["ideal", "real"] if a.version == "both" else [a.version]
    probes = [p for p in a.probes.split(",") if p]
    jobs = [(x.split(",")[0], x.split(",")[1], v, builders, a.boot, probes) for x in a.lists.split(";") for v in vers]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        out = list(ex.map(run_setting, jobs))
    rows, detail = [], {}
    for o in out:
        rows += o["rows"]
        detail[o["setting"]] = {k: v for k, v in o.items() if k != "rows"}
        c = o["coverage"]
        print(o["setting"], "| cov A %.2f B %.2f | prec A %.3f B %.3f | pool %d (true %d) patterns %s | OR|Z on T %.2f" % (
            c["A_cov"], c["B_cov"], c["A_prec"], c["B_prec"], c["pool"], c["pool_true"], c["patterns"], c["OR_given_Z_on_T"]))
        print("   balance p:", {k: "%.1e" % v["p"] for k, v in o["balance"].items()})
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / f"results/{a.tag}_summary.csv", index=False)
    json.dump(detail, open(ROOT / f"results/{a.tag}_detail.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for s, g in df.groupby(["A", "B", "version"], sort=False):
        t = g.pivot_table(index="estimator", columns="builder", values="err", sort=False) * 100
        t["MAE"] = t.abs().mean(axis=1)
        if a.boot:
            t["cover"] = g.groupby("estimator", sort=False).covers.sum()
            t["width"] = (g.ci_hi - g.ci_lo).groupby(g.estimator, sort=False).mean() * 100
        print("\n", s, "truth:", g.groupby("builder").truth.first().round(3).to_dict())
        print(t.round(1).to_string())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
