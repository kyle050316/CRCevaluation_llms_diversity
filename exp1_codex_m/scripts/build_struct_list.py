"""A non-LLM list: rule-based tail nomination mined from the CoDEx-M training graph (AMIE-style).

Rules: length 1 (r' => r, inverses allowed) and length 2 (r1 . r2 => r, intermediate node degree <= CAP),
confidence = support / body pairs whose head has relation r (PCA-style), mined on a sample of heads.
For each test query (h, r): score tails by noisy-or of rule confidences, drop tails already known for
(h, r) in train, nominate the top TOPK with score >= TAU.  Verified against the hidden labels like the
LLM lists: R_struct = 1 for nominated true pool facts, W_struct = 1 for nominated pool negatives.

usage: python -I build_struct_list.py RAW_DIR IN_PKL OUT_PKL
"""
import sys
import time

import numpy as np
import pandas as pd

RAW, IN, OUT = sys.argv[1:4]
CAP, N_LEARN, MIN_SUP, MIN_CONF, TOPK, TAU = 300, 10**6, 5, 0.01, 30, 0.02
t0 = time.time()
tr = pd.read_csv(f"{RAW}/codex_repo/data/triples/codex-m/train.txt", sep="\t", names=["h", "r", "t"])
items = pd.read_pickle(IN).reset_index(drop=True)
ent = pd.Index(sorted(set(tr.h) | set(tr.t) | set(items.h) | set(items.t)))
rel = pd.Index(sorted(set(tr.r) | set(items.r)))
E, R = len(ent), len(rel)
h, r, t = ent.get_indexer(tr.h), rel.get_indexer(tr.r), ent.get_indexer(tr.t)

# CSR adjacency with inverse edges (relation id + R)
src = np.concatenate([h, t]); rr = np.concatenate([r, r + R]); dst = np.concatenate([t, h])
o = np.argsort(src, kind="stable"); src, rr, dst = src[o], rr[o], dst[o]
ptr = np.searchsorted(src, np.arange(E + 1))
deg = np.diff(ptr)
known = set(((h.astype(np.int64) * R + r) * E + t).tolist())


def bodies(x0):
    """(tail, body id) pairs reachable from x0; body id = rel1 (length 1) or 2R + rel1 * 2R + rel2."""
    r1, x1 = rr[ptr[x0]:ptr[x0 + 1]], dst[ptr[x0]:ptr[x0 + 1]]
    outs_t, outs_b = [x1], [r1]
    for a, x in zip(r1, x1):
        if x == x0 or deg[x] > CAP:
            continue
        r2, x2 = rr[ptr[x]:ptr[x + 1]], dst[ptr[x]:ptr[x + 1]]
        keep = x2 != x0
        outs_t.append(x2[keep]); outs_b.append(2 * R + a * 2 * R + r2[keep])
    tt, bb = np.concatenate(outs_t), np.concatenate(outs_b)
    pair = np.unique(tt.astype(np.int64) * (2 * R + 4 * R * R) + bb)
    return pair // (2 * R + 4 * R * R), pair % (2 * R + 4 * R * R)


# ---- mine rules on a sample of training heads ----------------------------------------------------
rng = np.random.default_rng(0)
heads = np.unique(h)
learn = rng.choice(heads, size=min(N_LEARN, len(heads)), replace=False)
head_rels = pd.DataFrame({"h": h, "r": r}).drop_duplicates()
sup_parts, den_parts = [], []
for x0 in learn:
    tt, bb = bodies(x0)
    hr = head_rels.r.values[head_rels.h.values == x0]
    if len(hr) == 0:
        continue
    # support: body pairs (x0, tt) with (x0, r, tt) in train, excluding the identical length-1 edge
    for rel_r in hr:
        keys = (np.int64(x0) * R + rel_r) * E + tt
        hit = np.fromiter((k in known for k in keys.tolist()), bool, len(keys))
        hit &= bb != rel_r
        if hit.any():
            sup_parts.append(pd.DataFrame({"b": bb[hit], "r": rel_r}))
    ub, cnt = np.unique(bb, return_counts=True)
    for rel_r in hr:
        den_parts.append(pd.DataFrame({"b": ub, "r": rel_r, "n": cnt}))
sup = pd.concat(sup_parts).value_counts(["b", "r"]).rename("sup").reset_index()
den = pd.concat(den_parts).groupby(["b", "r"]).n.sum().rename("den").reset_index()
rules = sup.merge(den, on=["b", "r"])
rules = rules[(rules.b != rules.r)]
rules["conf"] = rules.sup / rules.den
rules = rules[(rules.sup >= MIN_SUP) & (rules.conf >= MIN_CONF)]
conf = {(int(b), int(rl)): c for b, rl, c in zip(rules.b, rules.r, rules.conf)}


def rel_name(x):
    return str(rel[x]) if x < R else f"{rel[x - R]}^-1"


def body_name(b):
    if b < 2 * R:
        return f"h -{rel_name(b)}-> t"
    b2 = b - 2 * R
    return f"h -{rel_name(b2 // (2 * R))}-> x -{rel_name(b2 % (2 * R))}-> t"


rules.assign(body=[body_name(int(b)) for b in rules.b], head=[str(rel[int(x)]) for x in rules.r]) \
    .sort_values(["head", "conf"], ascending=[True, False]).to_csv(f"{OUT}.rules.csv", index=False)
print(f"rules kept: {len(rules)}  ({time.time() - t0:.0f}s)", flush=True)

# ---- nominate tails for every test query ----------------------------------------------------------
items["R_struct"] = 0.0
items["W_struct"] = 0.0
items["S_struct"] = 0.0   # rule score of every candidate (label-free)
n_nom = n_q_nonempty = 0
qh, qr = ent.get_indexer(items.h), rel.get_indexer(items.r)
for (a, b), grp in items.groupby([qh, qr]):
    tt, bb = bodies(a)
    c = np.array([conf.get((int(x), int(b)), 0.0) for x in bb])
    m = c > 0
    if not m.any():
        continue
    s = pd.Series(np.log1p(-np.minimum(c[m], 0.999))).groupby(tt[m]).sum()
    score = 1 - np.exp(s)
    score = score[[((np.int64(a) * R + b) * E + x) not in known and x != a for x in score.index]]
    for i, tl in zip(grp.index, ent.get_indexer(grp.t)):
        items.loc[i, "S_struct"] = float(score.get(tl, 0.0))
    score = score[score >= TAU].sort_values(ascending=False).head(TOPK)
    if len(score) == 0:
        continue
    n_q_nonempty += 1
    n_nom += len(score)
    nominated = set(score.index.tolist())
    for i, tl, lab in zip(grp.index, ent.get_indexer(grp.t), grp.label):
        if tl in nominated:
            items.loc[i, "R_struct" if lab == 1 else "W_struct"] = 1.0
items.to_pickle(OUT)
pos = items.label == 1
print(f"queries with nominations: {n_q_nonempty}/{items.groupby(['h', 'r']).ngroups}  nominations: {n_nom}")
print(f"true pool facts captured: {int(items.R_struct.sum())}/{int(pos.sum())} "
      f"({items.R_struct[pos].mean():.3f})  pool negatives nominated: {int(items.W_struct.sum())}")
print(f"done in {time.time() - t0:.0f}s")
