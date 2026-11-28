"""Granularity sensitivity (CPU only): cluster canonical embeddings by average-linkage
cosine distance at several thresholds, with no judge. Writes, per threshold d:
  {q}_types_thrXX.jsonl   item -> cluster id (contiguous)
  {q}_leaders_thrXX.json  medoid canonical text per cluster (for feature rating)
Then:  semantic.py features --q q --tag _thrXX ; estimate.py --q q --types _thrXX"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.cluster import AgglomerativeClustering

DATA = Path(__file__).resolve().parent.parent / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--q", required=True)
ap.add_argument("--dists", default="0.05,0.10,0.15,0.20")
ap.add_argument("--data", default=None)
a = ap.parse_args()
if a.data:
    DATA = Path(a.data).resolve()

items = [json.loads(l) for l in open(DATA / f"{a.q}_items.jsonl")]
E = np.load(DATA / f"{a.q}_emb.npy")
valid = [i for i, r in enumerate(items) if r["valid"]]
for d in map(float, a.dists.split(",")):
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=d).fit_predict(E[valid])
    cid, leaders = {}, []
    for new, c in enumerate(np.unique(lab)):
        mem = [valid[k] for k in np.where(lab == c)[0]]
        cen = E[mem].mean(0)
        leaders.append(items[mem[int(np.argmax(E[mem] @ cen))]]["canonical"])
        for i in mem:
            cid[i] = new
    tag = f"_thr{int(round(d * 100)):02d}"
    with open(DATA / f"{a.q}_types{tag}.jsonl", "w") as f:
        for i, r in enumerate(items):
            extra = {k: r[k] for k in ("model", "batch_size", "item_position") if k in r}
            f.write(json.dumps({**extra, "stream": r["stream"], "call_index": r["call_index"],
                                "valid": r["valid"], "type_id": cid.get(i)}) + "\n")
    json.dump(leaders, open(DATA / f"{a.q}_leaders{tag}.json", "w"), indent=0)
    sizes = np.bincount(lab)
    print(f"{a.q} dist<{d}: {len(leaders)} clusters, singletons {int((sizes == 1).sum())}, "
          f"largest {int(sizes.max())}")
