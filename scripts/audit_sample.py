"""Blind audit sample of the judge's merge decisions (protocol §5 step 6, adapted).

Strata per question:
  merged         judge chose a candidate (pair: new item vs chosen candidate)
  near_unmerged  judge answered 0 but top candidate similarity is in the top half of such cases
  singleton      types with one valid member (pair: its leader vs nearest other leader)
Writes  audit/{q}_pairs.md   blind list: pair id + two texts, shuffled order, no decision/model
        audit/{q}_key.jsonl  pair id -> stratum, judge decision, models, b, sampling prob
"""
import argparse, json, random
from collections import Counter
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--q", required=True)
ap.add_argument("--n", default="60,60,30")
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
D = Path(a.data)
rng = random.Random(a.seed)
items = [json.loads(l) for l in open(D / f"{a.q}_items.jsonl")]
log = [json.loads(l) for l in open(D / f"{a.q}_judge_log.jsonl")]
types = [json.loads(l) for l in open(D / f"{a.q}_types.jsonl")]
leaders = json.load(open(D / f"{a.q}_leaders.json"))
E = np.load(D / f"{a.q}_emb.npy")
leader_item = {}
for r in log:
    if r["type_id"] not in leader_item and items[r["item"]]["canonical"] == leaders[r["type_id"]]:
        leader_item[r["type_id"]] = r["item"]


def ref_item(kind, ref):
    return leader_item[ref] if kind == "T" else ref


merged = [r for r in log if r["how"] == "nothink" and r["choice"] >= 1]
unm = [r for r in log if r["how"] == "nothink" and r["choice"] == 0 and r["cands"]]
cut = np.median([r["top_sim"] for r in unm]) if unm else 1.0
near = [r for r in unm if r["top_sim"] >= cut]
size = Counter(t["type_id"] for t in types if t["valid"])
single = [t for t, n in size.items() if n == 1 and t in leader_item]
nm, nn, ns = map(int, a.n.split(","))
pairs = []
for stratum, pool, k in [("merged", merged, nm), ("near_unmerged", near, nn)]:
    pick = rng.sample(pool, min(k, len(pool)))
    for r in pick:
        c = r["cands"][r["choice"] - 1] if stratum == "merged" else r["cands"][0]
        j = ref_item(c[0], c[1])
        pairs.append({"stratum": stratum, "i": r["item"], "j": j, "judge": "same" if stratum == "merged" else "different",
                      "sim": c[2], "prob": len(pick) / len(pool)})
L = {t: E[leader_item[t]] for t in leader_item}
pick = rng.sample(single, min(ns, len(single)))
for t in pick:
    others = [u for u in leader_item if u != t]
    sims = np.array([L[u] @ L[t] for u in others])
    u = others[int(np.argmax(sims))]
    pairs.append({"stratum": "singleton", "i": leader_item[t], "j": leader_item[u], "judge": "different",
                  "sim": float(sims.max()), "prob": len(pick) / len(single)})
# Enriched (not random) stratum: the 30 most similar pairs of distinct type leaders,
# where duplicate types (missed merges) are most likely. prob = None marks enrichment.
tl = sorted(leader_item)
M = np.array([L[t] for t in tl])
S = M @ M.T
iu = np.triu_indices(len(tl), 1)
order = np.argsort(-S[iu])[:30]
for o in order:
    t, u = tl[iu[0][o]], tl[iu[1][o]]
    pairs.append({"stratum": "close_types", "i": leader_item[t], "j": leader_item[u], "judge": "different",
                  "sim": float(S[iu[0][o], iu[1][o]]), "prob": None})
rng.shuffle(pairs)
out = D / "audit"
out.mkdir(exist_ok=True)
with open(out / f"{a.q}_pairs.md", "w") as f, open(out / f"{a.q}_key.jsonl", "w") as g:
    for n, p in enumerate(pairs):
        pid = f"{a.q}-{n:03d}"
        x, y = (p["i"], p["j"]) if rng.random() < 0.5 else (p["j"], p["i"])
        f.write(f"{pid}\n  A: {items[x]['canonical']}\n  B: {items[y]['canonical']}\n")
        g.write(json.dumps({"pair_id": pid, **{k: p[k] for k in ("stratum", "judge", "sim", "prob")},
                            "models": [items[p['i']].get("model"), items[p['j']].get("model")],
                            "b": [items[p['i']].get("batch_size"), items[p['j']].get("batch_size")]}) + "\n")
print(a.q, Counter(p["stratum"] for p in pairs), "near cut", round(float(cut), 3),
      "pools", {"merged": len(merged), "near": len(near), "singleton": len(single)})
