"""KGE rankings -> builder pair sets: top-k disease nodes per held-out drug, mapped to (lifted) MeSH UIs.

usage: python -I parse_kge.py KGE_JSON K OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(path, k, out):
    k = int(k)
    rank = json.load(open(path))
    dm = json.load(open(ROOT / "work/disease_map.json"))
    tr = json.load(open(ROOT / "work/truth.json"))
    T = {tuple(p) for p in tr["T"]}
    off = {tuple(p) for p in tr["OFF"]}
    drugs, dis = set(tr["drugs"]), set(tr["disease_universe"])
    pairs = set()
    for d, lst in rank.items():
        if d not in drugs:
            continue
        for node, _ in lst[:k]:
            for u in dm.get(node.split(":", 1)[1], []):
                if u in dis and (d, u) not in off:
                    pairs.add((d, u))
    n_in = len(pairs & T)
    print(Path(path).name, f"top{k}: drugs {sum(1 for d in rank if d in drugs)}, pairs {len(pairs)}, in T {n_in}, "
          f"precision {n_in / max(len(pairs), 1):.3f}")
    json.dump({"pairs": sorted(pairs), "stats": {"k": k, "pairs": len(pairs), "in_T": n_in}}, open(out, "w"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
