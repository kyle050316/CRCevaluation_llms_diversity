"""Apply type-level merges decided by the adjudicator (protocol §5 steps 5-7) to a judge
mapping. Writes {q}_types_adj.jsonl; merged types take the root id (root keeps its features)."""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--q", required=True)
a = ap.parse_args()
D = Path(a.data)
adj = json.load(open(D / "adjudication" / f"{a.q}_type_merges.json"))
root = {}
for root_id, members in adj["merge_groups"].items():
    for m in members:
        root[int(m)] = int(root_id)
rows = [json.loads(l) for l in open(D / f"{a.q}_types.jsonl")]
with open(D / f"{a.q}_types_adj.jsonl", "w") as f:
    for r in rows:
        t = r["type_id"]
        f.write(json.dumps({**r, "type_id": root.get(t, t) if t is not None else None}) + "\n")
n0 = len({r["type_id"] for r in rows if r["valid"]})
n1 = len({root.get(r["type_id"], r["type_id"]) for r in rows if r["valid"]})
print(f"{a.q}: {n0} judge types -> {n1} adjudicated types")
