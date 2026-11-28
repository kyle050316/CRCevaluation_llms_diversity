"""Score the blind audit: join audit/{q}_labels.jsonl (pair_id, label in same/different/uncertain)
with audit/{q}_key.jsonl and report judge error rates per stratum and by model mix."""
import argparse, json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--q", required=True)
a = ap.parse_args()
D = Path(a.data) / "audit"
key = {r["pair_id"]: r for r in map(json.loads, open(D / f"{a.q}_key.jsonl"))}
lab = {r["pair_id"]: r["label"] for r in map(json.loads, open(D / f"{a.q}_labels.jsonl"))}
by = defaultdict(lambda: defaultdict(int))
for pid, k in key.items():
    if pid not in lab:
        continue
    l = lab[pid]
    mix = "cross-model" if len(set(k["models"])) > 1 else k["models"][0]
    for g in (k["stratum"], f"{k['stratum']} / {mix}"):
        by[g]["n"] += 1
        by[g][l] += 1
        by[g]["disagree"] += (l != "uncertain" and l != k["judge"])
print(f"{a.q}: labelled {len(lab)}/{len(key)} pairs")
for g in sorted(by):
    s = by[g]
    dec = s["n"] - s["uncertain"]
    rate = s["disagree"] / dec if dec else float("nan")
    what = "false-merge rate" if g.startswith("merged") else "missed-merge rate"
    print(f"  {g:32s} n={s['n']:3d} same={s['same']:3d} diff={s['different']:3d} unc={s['uncertain']:2d} "
          f"| {what}: {rate:.2f}")
