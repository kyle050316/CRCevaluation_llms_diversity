"""Stage 4, step 2: estimates for the configuration kept after Experiments 1 and 2. Needs only data/ of this folder.

  list 1    PubTator3 'treat' relations found in 2 of the 8 random paper buckets (a random quarter of PubMed)
  list 2    OpenAI model from memory (two samples) ∪ Qwen2.5-7B from memory
  features  popularity  number of papers on the drug, number of papers on the disease, MeSH category of the disease
            literature  number of 'treat' papers for the pair in the 6 buckets list 1 does not use (log count, count > 0)
            term        facts about the disease term: number of entry terms, of tree positions, of folded descriptors, depth
  recipe    crc.py (one multinomial logit, cross-fitted by drug, recalibrated, per-model refit when the balance test rejects)

Three feature sets are run so that the effect of each addition is visible: popularity | popularity + literature |
popularity + literature + term (the kept one, 'final'). The naive estimate (the union of the two lists taken as the
whole truth) is computed alongside.

Which two buckets go into list 1 is arbitrary, so everything is computed for the 8 choices (buckets i, i+1) and averaged.
Uncertainty: drugs are resampled with replacement (the lists, the features and q are recomputed on each resample),
an equal number of resamples for each of the 8 choices.

usage: python -I stage4/run.py [--boot 200] [--workers 10]
writes results/point.csv, results/boot.csv (one row per bucket choice x feature set [x resample]) and results/calibration.json
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crc  # noqa: E402

MODELS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
K_BUCKETS = 2
LIST2 = ["OM0", "OM1", "QM"]
FEATURES = {"popularity": ("pop",), "pop_lit": ("pop", "lit"), "final": ("pop", "lit", "term")}
STRATA = (("0", 0, 0), ("1_3", 1, 3), ("4_19", 4, 19), ("20", 20, 10 ** 9))     # number of papers outside list 1
_C = {}


def table():
    if not _C:
        d = pd.read_csv(HERE / "data/pairs.csv.gz"); g = [c for c in d.columns if c.startswith("g_")]
        _C.update(drug=d.drug.values, t=d[[f"t{i}" for i in range(8)]].values, l2=d[LIST2].values.any(1), cats=d[g].values.astype(float),
                  pop=np.column_stack([np.log1p(d.drug_papers), np.log1p(d.dis_papers), d[g].values]),
                  term=np.column_stack([np.log1p(d.term_entry), np.log1p(d.term_tree), np.log1p(d.term_folded), d.term_depth]),
                  hits={m: d["hit_" + m].values.astype(bool) for m in MODELS}, kr=d.kr_drug.values.astype(bool),
                  cnt=pd.read_csv(HERE / "data/model_counts.csv").set_index("drug"))
    return _C


def run(job):
    """job = (first bucket of list 1, feature set, seed); seed < 0 is the full data, otherwise one resample of drugs"""
    rot, method, seed = job
    with threadpool_limits(1):
        D = table(); n = len(D["drug"])
        if seed < 0:
            idx, clu, M = np.arange(n), D["drug"], D["cnt"].sum()
        else:
            rng = np.random.default_rng(90_000 + seed); ud = np.unique(D["drug"])
            by = {u: np.where(D["drug"] == u)[0] for u in ud}; ds = rng.choice(ud, size=len(ud), replace=True)
            idx = np.concatenate([by[u] for u in ds]); clu = np.concatenate([np.full(len(by[u]), j) for j, u in enumerate(ds)])
            M = D["cnt"].reindex(ds).fillna(0).sum()
        bk = [(rot + j) % 8 for j in range(K_BUCKETS)]; t = D["t"][idx]
        R1 = t[:, bk].sum(1) > 0; R2 = D["l2"][idx]; c = R1.astype(int) + 2 * R2.astype(int) - 1   # 10 -> 0, 01 -> 1, 11 -> 2, 00 -> -1
        ko = t[:, [i for i in range(8) if i not in bk]].sum(1)
        blocks = dict(pop=D["pop"][idx], lit=np.column_stack([np.log1p(ko), (ko > 0).astype(float)]), term=D["term"][idx])
        hits = {m: D["hits"][m][idx] for m in MODELS}
        est = crc.estimate(np.column_stack([blocks[b] for b in FEATURES[method]]), c, clu, hits, D["cats"][idx], n_rep=5 if seed < 0 else 1, seed=max(seed, 0))
        cap = c >= 0; w = cap / est["pi"]; kr = D["kr"][idx]
        row = dict(rotation=rot, method=method, seed=seed, N_true=len(idx), N_naive=int(cap.sum()), N_est=float(w.sum()),
                   n10=int((c == 0).sum()), n01=int((c == 1).sum()), n11=int((c == 2).sum()), n00=int((c < 0).sum()))
        for lab, lo, hi in STRATA:
            s = (ko >= lo) & (ko <= hi); row[f"S{lab}_true"] = int(s.sum()); row[f"S{lab}_est"] = float(w[s].sum())
        for m in MODELS:
            h = hits[m]; dom = kr if m.startswith("KR") else np.ones(len(idx), bool)      # recall of RotatE is over the drugs it was asked about
            wm = cap / est["models"][m]["pi"]
            row.update({f"M_{m}": float(M[m]), f"refit_{m}": int(est["models"][m]["refit"]), f"balp_{m}": est["models"][m]["p"],
                        f"TP_true_{m}": int(h.sum()), f"TP_naive_{m}": int((h & cap).sum()), f"TP_shared_{m}": float(w[h].sum()), f"TP_est_{m}": float(wm[h].sum()),
                        f"D_true_{m}": int(dom.sum()), f"D_naive_{m}": int((cap & dom).sum()), f"D_shared_{m}": float(w[dom].sum()), f"D_est_{m}": float(wm[dom].sum())})
        extra = dict(pi=est["pi"], cap=cap) if seed < 0 else None
    return row, extra


def pool_run(jobs, workers, label):
    t0 = time.time(); out = []
    with Pool(workers) as p:
        for i, r in enumerate(p.imap(run, jobs, chunksize=2)):
            out.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print("%s: %d / %d, %.0fs" % (label, i + 1, len(jobs), time.time() - t0), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=200); ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    pt = pool_run([(i, m, -1) for m in FEATURES for i in range(8)], a.workers, "full data")
    pd.DataFrame([r for r, _ in pt]).to_csv(HERE / "results/point.csv", index=False)
    cal = {}
    for m in FEATURES:                      # calibration of pi over all true pairs, the 8 bucket choices pooled
        pi = np.concatenate([e["pi"] for r, e in pt if r["method"] == m]); cap = np.concatenate([e["cap"] for r, e in pt if r["method"] == m])
        order = np.argsort(pi, kind="stable"); bins = np.array_split(order, 10)
        cal[m] = dict(bins=[dict(pi_hat=float(pi[b].mean()), captured=float(cap[b].mean()), n=int(len(b))) for b in bins],
                      mean_pi_hat=float(pi.mean()), captured=float(cap.mean()))
    json.dump(cal, open(HERE / "results/calibration.json", "w"), indent=1)
    if a.boot:
        bt = pool_run([(i, m, 1000 * i + s) for m in FEATURES for i in range(8) for s in range(a.boot // 8)], a.workers, "resamples")
        pd.DataFrame([r for r, _ in bt]).to_csv(HERE / "results/boot.csv", index=False)
    print("DONE", flush=True)
