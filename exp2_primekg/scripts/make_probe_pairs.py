"""Pairs to score with the probe LLMs: the truth T, every LLM list (raw) and every builder output.
(PubTator lists are only used in the ideal version, where they are a subset of T.)
writes work/probe_pairs.jsonl {qid, drug, dis, drug_name, disease_name}
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    names = json.load(open(ROOT / "work/mesh_names.json"))
    pairs = {tuple(p) for p in tr["T"]}
    for d in ["lists", "builders"]:
        for p in sorted((ROOT / f"work/{d}").glob("*.json")):
            pairs |= {tuple(x) for x in json.load(open(p))["pairs"]}
    with open(ROOT / "work/probe_pairs.jsonl", "w") as f:
        for drug, dis in sorted(pairs):
            f.write(json.dumps({"qid": f"{drug}|{dis}", "drug": drug, "dis": dis, "drug_name": dm[drug]["name"],
                                "disease_name": names.get(dis, dis)}) + "\n")
    print("probe pairs:", len(pairs))


if __name__ == "__main__":
    main()
