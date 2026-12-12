"""List A without a date cut-off: PubTator3 'treat' relations from a random subset of papers.

The 2004 cut-off (BXold) gives drugs first studied after 2004 a capture probability of exactly 0 (a structural zero,
which violates positivity). Here every PMID is put in one of 8 buckets by a fixed hash of the PMID, independent of
the drug, the disease and the year. A list made from buckets {0..k-1} keeps each paper with probability k/8, so any
pair with at least one 'treat' paper has a positive capture probability.

writes work/pubtator_buckets.parquet: drug, dis, t0..t7 (number of 'treat' PMIDs in each bucket)
usage: python -I build_bx_split.py
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = 8


def bucket(pmid: int) -> int:
    return ((pmid * 2654435761) % 4294967296) >> 29  # top 3 bits of a Knuth multiplicative hash


def main():
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    drugs, dis_u = set(tr["drugs"]), set(tr["disease_universe"])
    ui2drug = defaultdict(set)
    for db, v in dm.items():
        if db in drugs:
            for ui in v.get("pt_mesh", v["mesh"]):  # v2: MeSH ids PubTator3 uses for the drug (add_pt_ids.py)
                ui2drug[ui].add(db)
    lift = json.load(open(ROOT / "work/lift.json"))
    cnt = defaultdict(lambda: [0] * NB)
    seen = set()
    with gzip.open(ROOT / "raw/pubtator3/relation2pubtator3.gz", "rt") as f:
        for line in f:
            pmid, rtype, a, b = line.rstrip("\n").split("\t")
            if rtype != "treat":
                continue
            ta, ia = a.split("|", 1); tb, ib = b.split("|", 1)
            if {ta, tb} != {"Chemical", "Disease"}:
                continue
            chem, dis = (ia, ib) if ta == "Chemical" else (ib, ia)
            if not (chem.startswith("MESH:") and dis.startswith("MESH:")) or chem[5:] not in ui2drug:
                continue
            pm = int(pmid); bk = bucket(pm)
            for dl in lift.get(dis[5:], ()):
                if dl not in dis_u:
                    continue
                for db in ui2drug[chem[5:]]:
                    key = (db, dl, pm)
                    if key in seen:  # count each paper once per pair
                        continue
                    seen.add(key)
                    cnt[(db, dl)][bk] += 1
    df = pd.DataFrame([{"drug": d, "dis": s, **{f"t{i}": c[i] for i in range(NB)}} for (d, s), c in cnt.items()])
    df.to_parquet(ROOT / "work/pubtator_buckets.parquet")
    T = {tuple(p) for p in tr["T"]}
    inT = [(d, s) in T for d, s in zip(df.drug, df.dis)]
    for k in [2, 3, 4, 8]:
        cols = [f"t{i}" for i in range(k)]
        s = df[df[cols].sum(axis=1) > 0]
        sT = sum((d, x) in T for d, x in zip(s.drug, s.dis))
        print(f"buckets 0..{k - 1} ({k}/8 of papers): {len(s)} pairs, coverage of T {sT / len(T):.3f}, precision {sT / len(s):.3f}")
    print("pairs with any treat paper:", len(df), "in T:", sum(inT))


if __name__ == "__main__":
    main()
