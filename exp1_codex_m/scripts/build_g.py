"""Score the CoDEx-M triple-classification pool with the ssl-relation-prediction ComplEx
checkpoint and pick per-relation thresholds on the validation pool (max accuracy).

usage: python -I build_g.py RAW_DIR OUT_DIR
"""
import sys
import numpy as np
import pandas as pd
import torch

RAW, OUT = sys.argv[1], sys.argv[2]
CD = f"{RAW}/codex_repo/data/triples/codex-m"


def read(name, label):
    df = pd.read_csv(f"{CD}/{name}", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
    df["label"] = label
    return df


valid = pd.concat([read("valid.txt", 1), read("valid_negatives.txt", 0)], ignore_index=True)
test = pd.concat([read("test.txt", 1), read("test_negatives.txt", 0)], ignore_index=True)

ent = dict(pd.read_csv(f"{RAW}/ssl_ckpt/ent_id", sep="\t", header=None, dtype={0: str, 1: int}).values)
rel = dict(pd.read_csv(f"{RAW}/ssl_ckpt/rel_id", sep="\t", header=None, dtype={0: str, 1: int}).values)
n_rel = len(rel)
sd = torch.load(f"{RAW}/ssl_ckpt/best_valid.model", map_location="cpu", weights_only=True)
E, R = sd["embeddings.0.weight"].double(), sd["embeddings.1.weight"].double()
rank = E.shape[1] // 2


def complex_score(hi, ri, ti):
    h, r, t = E[hi], R[ri], E[ti]
    h0, h1, r0, r1, t0, t1 = h[:, :rank], h[:, rank:], r[:, :rank], r[:, rank:], t[:, :rank], t[:, rank:]
    return ((h0 * r0 - h1 * r1) * t0 + (h0 * r1 + h1 * r0) * t1).sum(1).numpy()


def add_scores(df):
    hi = torch.tensor(df.h.map(ent).values)
    ti = torch.tensor(df.t.map(ent).values)
    ri = torch.tensor(df.r.map(rel).values)
    df["s_fwd"] = complex_score(hi, ri, ti)
    df["s_rec"] = complex_score(ti, ri + n_rel, hi)
    df["s_avg"] = (df.s_fwd + df.s_rec) / 2
    return df


valid, test = add_scores(valid), add_scores(test)


def best_threshold(s, y):
    order = np.argsort(s)
    s, y = s[order], y[order]
    cand = np.concatenate([[s[0] - 1], (s[1:] + s[:-1]) / 2, [s[-1] + 1]])
    # accuracy when predicting score >= c as positive
    pos_above = y.sum() - np.concatenate([[0], np.cumsum(y)])
    neg_below = np.concatenate([[0], np.cumsum(1 - y)])
    acc = (pos_above + neg_below) / len(y)
    return cand[int(np.argmax(acc))]


rows = []
for col in ["s_fwd", "s_rec", "s_avg"]:
    glob = best_threshold(valid[col].values, valid.label.values)
    thr = {r: best_threshold(g[col].values, g.label.values) for r, g in valid.groupby("r")}
    pred = (test[col] >= test.r.map(thr).fillna(glob)).astype(int)
    D, TP = int(pred.sum()), int((pred & test.label).sum())
    acc = float((pred == test.label).mean())
    rows.append(dict(score=col, D=D, TP=TP, precision=TP / D, accuracy=acc))
    test[f"pred_{col}"] = pred
    test[f"thr_{col}"] = test.r.map(thr).fillna(glob)
print(pd.DataFrame(rows).to_string(index=False))
test.to_parquet(f"{OUT}/test_pool_scored.parquet") if False else test.to_pickle(f"{OUT}/test_pool_scored.pkl")
valid.to_pickle(f"{OUT}/valid_pool_scored.pkl")
