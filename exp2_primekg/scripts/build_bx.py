"""Step 3: list BX from PubTator3 (BioREx relations), plus literature features for Z.

Keeps Chemical–Disease relations whose chemical is one of the in-scope drugs (via its MeSH id) and whose disease
is in the disease universe (MeSH disease UIs of PrimeKG drug–disease edges). For every (drug, disease) pair it
records the number of PMIDs per relation type and the smallest PMID (a proxy for the first year).
BX = pairs with >= 1 'treat' PMID. Coverage of the truth T is reported for several thresholds and PMID cut-offs.

writes work/pubtator_pairs.parquet
usage: python -I build_bx.py
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    drugs = set(tr["drugs"])
    dis_u = set(tr["disease_universe"])
    T = {tuple(p) for p in tr["T"]}
    NEG = {tuple(p) for p in tr["NEG"]}
    OFF = {tuple(p) for p in tr["OFF"]}
    ui2drug = defaultdict(set)
    for db, v in dm.items():
        if db in drugs:
            for ui in v.get("pt_mesh", v["mesh"]):  # v2: MeSH ids PubTator3 uses for the drug (add_pt_ids.py)
                ui2drug[ui].add(db)
    lift = json.load(open(ROOT / "work/lift.json"))
    cnt = defaultdict(lambda: defaultdict(int))
    first = {}
    drug_pm, dis_pm = defaultdict(set), defaultdict(set)
    n = 0
    with gzip.open(ROOT / "raw/pubtator3/relation2pubtator3.gz", "rt") as f:
        for line in f:
            n += 1
            pmid, rtype, a, b = line.rstrip("\n").split("\t")
            ta, ia = a.split("|", 1); tb, ib = b.split("|", 1)
            if {ta, tb} != {"Chemical", "Disease"}:
                continue
            chem, dis = (ia, ib) if ta == "Chemical" else (ib, ia)
            if not (chem.startswith("MESH:") and dis.startswith("MESH:")):
                continue
            chem, dis = chem[5:], dis[5:]
            if chem not in ui2drug:
                continue
            pm = int(pmid)
            for db in ui2drug[chem]:
                drug_pm[db].add(pm)
            for dl in lift.get(dis, ()):
                if dl not in dis_u:
                    continue
                dis_pm[dl].add(pm)
                for db in ui2drug[chem]:
                    key = (db, dl)
                    cnt[key][rtype] += 1
                    cnt[key]["any"] += 1
                    if rtype == "treat":
                        first[key] = min(first.get(key, pm), pm)
    print("relation lines read:", n, "| drug–disease pairs with any relation:", len(cnt))
    rows = []
    for (db, dis), c in cnt.items():
        rows.append({"drug": db, "dis": dis, **c, "first_treat_pmid": first.get((db, dis), np.nan)})
    df = pd.DataFrame(rows).fillna({k: 0 for k in ["treat", "cause", "associate", "negative_correlate",
                                                   "positive_correlate", "prevent", "cotreat", "compare",
                                                   "inhibit", "stimulate", "interact", "drug_interact"]})
    df["label"] = [("T" if (a, b) in T else "NEG" if (a, b) in NEG else "OFF" if (a, b) in OFF else "F")
                   for a, b in zip(df.drug, df.dis)]
    df.to_parquet(ROOT / "work/pubtator_pairs.parquet")
    pd.DataFrame({"drug": list(drug_pm), "n_pmid": [len(v) for v in drug_pm.values()]}).to_csv(
        ROOT / "work/drug_pmids.csv", index=False)
    pd.DataFrame({"dis": list(dis_pm), "n_pmid": [len(v) for v in dis_pm.values()]}).to_csv(
        ROOT / "work/dis_pmids.csv", index=False)
    nT = len(T)
    print(f"|T| = {nT}; pairs with any relation that are in T: {(df.label == 'T').sum()} ({(df.label == 'T').mean():.3f} of pairs)")
    for k in [1, 2, 3, 5, 10]:
        s = df[df.treat >= k]
        print(f"BX treat>={k}: size {len(s)}, in T {(s.label == 'T').sum()} (coverage {(s.label == 'T').sum() / nT:.3f}, "
              f"precision {(s.label == 'T').mean():.3f}), contraindicated {(s.label == 'NEG').mean():.3f}, off-label {(s.label == 'OFF').mean():.3f}")
    s = df[df.treat >= 1]
    for cut in [10_000_000, 15_000_000, 20_000_000, 25_000_000, 30_000_000]:
        ss = s[s.first_treat_pmid < cut]
        print(f"BX treat>=1, first PMID < {cut:,}: size {len(ss)}, coverage {(ss.label == 'T').sum() / nT:.3f}, precision {(ss.label == 'T').mean():.3f}")


if __name__ == "__main__":
    main()
