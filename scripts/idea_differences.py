"""How the ideas of two models differ, Q1 (descriptive, CPU only). Default pair: gpt-6.2-sol vs claude-opus-5-5
(data/claude_pair), type mapping dist < 0.20.
Per type (cluster of canonical ideas): k_m, k_n = number of each model's M = 600 calls that contain it.
  1. Concentration: share of each model's ideas in its 10 / 50 most frequent types; effective number of types
     exp(H) (Shannon) and 1 / sum p^2 (Simpson), from the idea shares of the types.
  2. The most frequent types of each model, with the other model's count.
  3. Types only one model produced, most frequent first, each with the nearest type the other model produced and
     their average-linkage distance: the mean cosine distance between their members (bge-m3 embeddings of the
     canonical sentences), the same distance the clustering cut uses. The same idea worded differently by two
     models is at 0.12-0.27; clearly different ideas are near 0.44. So a distance below 0.30 is counted as the
     same idea in other words, and one above 0.35 as an idea the other model did not produce.
  4. Themes: types grouped by Ward clustering of the normalized type centroids into --themes groups, with each
     model's share of ideas and number of types per theme.
Usage: idea_differences.py [--kind claude] [--tag _thr20] [--themes 20]
Writes data/{pair dir}/q1_differences{tag}.json and prints the tables.
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_overlap import PAIRS20

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="claude")
ap.add_argument("--tag", default="_thr20")
ap.add_argument("--themes", type=int, default=20)
ap.add_argument("--top", type=int, default=15)
a = ap.parse_args()
d, sa, sb, name, models = PAIRS20[a.kind]
items = [json.loads(l) for l in open(f"{d}/q1_items.jsonl")]
types = [json.loads(l) for l in open(f"{d}/q1_types{a.tag}.jsonl")]
E = np.load(f"{d}/q1_emb.npy")
leaders = json.load(open(f"{d}/q1_leaders{a.tag}.json"))
T = len(leaders)

calls = {sa: defaultdict(set), sb: defaultdict(set)}
ideas = {sa: Counter(), sb: Counter()}
members = defaultdict(list)
example = {}
for i, (it, ty) in enumerate(zip(items, types)):
    if not ty["valid"] or ty["type_id"] is None:
        continue
    t, s = ty["type_id"], ty["stream"]
    calls[s][t].add(ty["call_index"])
    ideas[s][t] += 1
    members[t].append(i)
    example.setdefault((t, s), it["item_text"])
k = {s: np.array([len(calls[s].get(t, ())) for t in range(T)]) for s in (sa, sb)}
w = {s: np.array([ideas[s].get(t, 0) for t in range(T)], float) for s in (sa, sb)}
U = np.stack([E[members[t]].mean(0) for t in range(T)])   # mean of unit vectors: U_a . U_b = mean pairwise cosine
C = U / np.linalg.norm(U, axis=1, keepdims=True)
M = {s: len({ty["call_index"] for ty in types if ty["stream"] == s}) for s in (sa, sb)}
lab = dict(zip((sa, sb), models))
out = {"pair": name, "mapping": a.tag, "types": T, "calls": M}


def short(x, n=110):
    x = " ".join(x.split())
    return x if len(x) <= n else x[:n - 1] + "…"


print(f"== {name}, {a.tag[1:]}: {T} types, calls {M[sa]} / {M[sb]}")
print("\n1. Concentration")
out["concentration"] = {}
for s in (sa, sb):
    p = w[s][w[s] > 0] / w[s].sum()
    srt = np.sort(p)[::-1]
    c = {"types": int((w[s] > 0).sum()), "top10": float(srt[:10].sum()), "top50": float(srt[:50].sum()),
         "eff_shannon": float(np.exp(-(p * np.log(p)).sum())), "eff_simpson": float(1 / (p ** 2).sum()),
         "types_in_half_the_calls": int((k[s] >= M[s] / 2).sum())}
    out["concentration"][s] = c
    print(f"  {lab[s]:30s} types {c['types']:5d}  top-10 share {c['top10']:.2f}  top-50 share {c['top50']:.2f}  "
          f"effective types exp(H) {c['eff_shannon']:.0f}, 1/sum p^2 {c['eff_simpson']:.0f}  "
          f"types in >= half the calls {c['types_in_half_the_calls']}")

print("\n2. Most frequent types (calls containing the type, of 600)")
out["top"] = {}
for s, o in ((sa, sb), (sb, sa)):
    order = np.argsort(-k[s])[:a.top]
    out["top"][s] = [{"type": int(t), "k_self": int(k[s][t]), "k_other": int(k[o][t]), "leader": leaders[t]}
                     for t in order]
    print(f"  {lab[s]}")
    for t in order:
        print(f"    {k[s][t]:4d} vs {k[o][t]:4d}  {short(leaders[t])}")

print("\n3. Types only one model produced (most frequent first), with the nearest type of the other model")
out["only"] = {}
for s, o in ((sa, sb), (sb, sa)):
    only = np.where((k[s] > 0) & (k[o] == 0))[0]
    other = np.where(k[o] > 0)[0]
    sim = U[only] @ U[other].T
    nn = other[sim.argmax(1)]
    dist = 1 - sim.max(1)
    order = np.argsort(-k[s][only])
    mass = w[s][only].sum() / w[s].sum()
    far, near = dist > 0.35, dist < 0.30
    out["only"][s] = {"types": int(len(only)), "idea_share": float(mass),
                      "types_near": int(near.sum()), "idea_share_near": float(w[s][only[near]].sum() / w[s].sum()),
                      "types_far": int(far.sum()), "idea_share_far": float(w[s][only[far]].sum() / w[s].sum()),
                      "list": [{"type": int(only[j]), "k": int(k[s][only[j]]), "leader": leaders[only[j]],
                                "example": example[(int(only[j]), s)], "nearest": leaders[nn[j]],
                                "nearest_k_other": int(k[o][nn[j]]), "dist": float(dist[j])}
                               for j in order[:60]]}
    print(f"  {lab[s]} only: {len(only)} types, {mass:.1%} of its ideas. Nearest other-model type at distance "
          f"< 0.30: {near.sum()} types, {out['only'][s]['idea_share_near']:.1%} of its ideas; > 0.35: {far.sum()} types, "
          f"{out['only'][s]['idea_share_far']:.1%} of its ideas")
    print("    most frequent:")
    for j in order[:a.top]:
        print(f"    {k[s][only[j]]:4d}  {short(leaders[only[j]], 80)}\n"
              f"          nearest ({dist[j]:.2f}, {k[o][nn[j]]} calls of the other): {short(leaders[nn[j]], 80)}")
    fo = [j for j in order if far[j]]
    out["only"][s]["far_list"] = [{"type": int(only[j]), "k": int(k[s][only[j]]), "leader": leaders[only[j]],
                                   "example": example[(int(only[j]), s)], "nearest": leaders[nn[j]],
                                   "dist": float(dist[j])} for j in fo[:60]]
    print("    most frequent with nearest other-model type at distance > 0.35:")
    for j in fo[:a.top]:
        print(f"    {k[s][only[j]]:4d}  ({dist[j]:.2f})  {short(leaders[only[j]], 100)}")

print(f"\n4. Themes (Ward clustering of the type centroids into {a.themes} groups)")
th = AgglomerativeClustering(n_clusters=a.themes, linkage="ward").fit_predict(C)
rows = []
for c in np.unique(th):
    ts = np.where(th == c)[0]
    sm, sn = w[sa][ts].sum() / w[sa].sum(), w[sb][ts].sum() / w[sb].sum()
    tot = w[sa][ts] + w[sb][ts]
    names = [leaders[t] for t in ts[np.argsort(-tot)][:3]]
    rows.append({"theme": int(c), "share_m": float(sm), "share_n": float(sn), "types_m": int((k[sa][ts] > 0).sum()),
                 "types_n": int((k[sb][ts] > 0).sum()), "types_both": int(((k[sa][ts] > 0) & (k[sb][ts] > 0)).sum()),
                 "names": names})
rows.sort(key=lambda r: -(r["share_m"] + r["share_n"]))
out["themes"] = rows
print(f"  {len(rows)} themes. Columns: idea share {lab[sa]} / {lab[sb]}, types {lab[sa]} / {lab[sb]} / both")
for r in rows[:40]:
    print(f"    {r['share_m']:.3f} / {r['share_n']:.3f}   {r['types_m']:4d} / {r['types_n']:4d} / {r['types_both']:4d}   "
          f"{short(r['names'][0], 70)}  |  {short(r['names'][1], 50) if len(r['names']) > 1 else ''}")
json.dump(out, open(f"{d}/q1_differences{a.tag}.json", "w"), indent=1)
