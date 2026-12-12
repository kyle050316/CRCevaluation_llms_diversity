"""Recall on CoDEx-M when g answers only the questions a list covers (design B), for (h, r) and head questions.

Targets (truth): recall_all = TP / N (g answers every question); recall_B = TP_B / N (g answers covered questions
only, so facts of uncovered questions count as missed); recall_in_cov = TP_B / N_cov (facts of covered questions).
Estimates: naive (observed hits / observed facts) and CRC-IPW with the base and the enriched Z (weights from
boot_fit.py, rep 0). The CRC estimate is the same under both designs, because every observed fact lies in a covered
question and g answers those. The error against recall_B is split into numerator and denominator parts:
    est - recall_B = (TP_hat - TP_B) / N_hat  +  TP_B (1/N_hat - 1/N).
g's hit rate is also reported on observed facts, on missed facts of covered questions and on facts of uncovered
questions (uses the truth).

usage: python -I recall_design_b.py PKL KGE_DIR FULL_NPZ
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import zfeat  # noqa: E402

PKL, KGE, FULL = sys.argv[1:4]
items = zfeat.add_merged(pd.read_pickle(PKL).reset_index(drop=True))
y = items.label.values.astype(bool)
R1, R2 = items["R_llmall"].values > 0, items["R_struct"].values > 0
obs = R1 | R2


def best_threshold(s, lab):
    o = np.argsort(s)
    s, lab = s[o], lab[o]
    cand = np.concatenate([[s[0] - 1], (s[1:] + s[:-1]) / 2, [s[-1] + 1]])
    acc = (lab.sum() - np.concatenate([[0], np.cumsum(lab)])) + np.concatenate([[0], np.cumsum(1 - lab)])
    return cand[int(np.argmax(acc))]


models = {"ComplEx-ssl (g)": items.g.values.astype(float)}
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
names = list(models)
G = np.column_stack([models[k] for k in names]).astype(bool)

zf = np.load(FULL)
oi = zf["obs_index"]
assert np.array_equal(oi, np.flatnonzero(obs & y))
w = {z: np.nan_to_num(zf[f"ipw_{z}"][0].astype(float)) for z in ["old", "new"]}
N = y.sum()
for unit in ["hr", "h"]:
    key = items.h if unit == "h" else items.h + "|" + items.r
    covq = pd.Series(obs & y).groupby(key.values).transform("max").values.astype(bool)   # item's question covered
    N_cov = (y & covq).sum()
    print(f"\n[{unit}] true facts {N}: observed {(obs & y).sum()}, missed in covered questions "
          f"{(y & covq & ~obs).sum()}, in uncovered questions {(y & ~covq).sum()}")
    rows = []
    for j, mdl in enumerate(names):
        g = G[:, j]
        TP, TP_B = (g & y).sum(), (g & y & covq).sum()
        row = dict(model=mdl, rec_all=100 * TP / N, rec_B=100 * TP_B / N, rec_in_cov=100 * TP_B / N_cov,
                   naive=100 * (g & y & obs).sum() / (y & obs).sum(),
                   hit_obs=100 * g[y & obs].mean(), hit_missed_cov=100 * g[y & covq & ~obs].mean(),
                   hit_uncov=100 * g[y & ~covq].mean())
        for z in ["old", "new"]:
            tph, nh = w[z] @ g[oi], w[z].sum()
            row[f"crc_{z}"] = 100 * tph / nh
            if j == 0:
                row["N_hat_" + z] = nh
            row[f"num_{z}"] = 100 * (tph - TP_B) / nh
            row[f"den_{z}"] = 100 * TP_B * (1 / nh - 1 / N)
        rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.drop(columns=[c for c in df if c.startswith("N_hat")]).round(1).to_string(index=False))
    print(f"  N_hat base {rows[0]['N_hat_old']:.0f}, enriched {rows[0]['N_hat_new']:.0f} (N {N}, N_cov {N_cov})")
    for c in ["naive", "crc_old", "crc_new"]:
        print(f"  {c}: MAE vs rec_all {(df[c] - df.rec_all).abs().mean():.2f}, vs rec_B {(df[c] - df.rec_B).abs().mean():.2f}, "
              f"vs rec_in_cov {(df[c] - df.rec_in_cov).abs().mean():.2f}")
