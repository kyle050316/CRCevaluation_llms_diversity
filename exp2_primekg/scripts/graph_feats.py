"""Pair-level graph features for Z ("graph probe"), from PrimeKG without any drug–disease edge.

For a drug d and a disease category s (MeSH depth 4):
  g_shared   : |targets(d) ∩ genes(s)|            targets from drug_protein, genes from disease_protein
  g_shared1  : |(targets(d) ∪ PPI-neighbours(targets(d))) ∩ genes(s)|
  g_frac1    : g_shared1 / |genes(s)|
None of these uses indication, contraindication or off-label edges (the truth), and none uses literature, so they
define no list and can enter Z for every list setting. They mimic what a KGE builder sees.

writes work/graph_feats.parquet (drug, dis, g_shared, g_shared1, g_frac1) for T, every builder output and the LLM lists
usage: python -I graph_feats.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    kg = pd.read_csv(ROOT / "raw/primekg/kg.csv", usecols=["relation", "x_id", "x_type", "y_id", "y_type"],
                     dtype=str)
    kg = kg[kg.relation.isin(["drug_protein", "disease_protein", "protein_protein"])]
    targets, dgenes, ppi = defaultdict(set), defaultdict(set), defaultdict(set)
    dmap = json.load(open(ROOT / "work/disease_map.json"))
    for r, xi, xt, yi, yt in kg.itertuples(index=False):
        if r == "drug_protein" and xt == "drug":
            targets[xi].add(yi)
        elif r == "disease_protein" and xt == "disease":
            for ui in dmap.get(xi, ()):
                dgenes[ui].add(yi)
        elif r == "protein_protein":
            ppi[xi].add(yi)
    print("drugs with targets", len(targets), "| disease categories with genes", len(dgenes), "| proteins in PPI", len(ppi))
    pairs = {tuple(p) for p in json.load(open(ROOT / "work/truth.json"))["T"]}
    for d in ["builders", "lists"]:
        for f in (ROOT / f"work/{d}").glob("*.json"):
            pairs |= {tuple(p) for p in json.load(open(f))["pairs"]}
    hop1 = {}
    rows = []
    for dr, s in sorted(pairs):
        t = targets.get(dr, set())
        if dr not in hop1:
            n1 = set(t)
            for p in t:
                n1 |= ppi.get(p, set())
            hop1[dr] = n1
        gs = dgenes.get(s, set())
        a = len(t & gs); b = len(hop1[dr] & gs)
        rows.append({"drug": dr, "dis": s, "g_shared": a, "g_shared1": b, "g_frac1": b / len(gs) if gs else 0.0})
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "work/graph_feats.parquet")
    T = set(map(tuple, json.load(open(ROOT / "work/truth.json"))["T"]))
    inT = np.array([(a, b) in T for a, b in zip(df.drug, df.dis)])
    print(f"{len(df)} pairs; mean g_shared1 in T {df.g_shared1[inT].mean():.1f} vs not in T {df.g_shared1[~inT].mean():.1f}")


if __name__ == "__main__":
    main()
