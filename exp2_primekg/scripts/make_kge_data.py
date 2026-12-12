"""Step 5a: training graph for the KGE builders.

Drops the two largest, least relevant relation types (anatomy–protein, drug–drug), holds out 20% of the in-scope
drugs (seed 0) and removes all their indication and off-label edges (contraindications are kept: they are known
at prediction time). The KGE builders then rank diseases for every held-out drug.
writes work/kge/train.tsv.gz (head, relation, tail as node keys), work/kge/heldout.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DROP = {"anatomy_protein_present", "anatomy_protein_absent", "drug_drug", "cellcomp_protein", "cellcomp_cellcomp",
        "molfunc_protein", "molfunc_molfunc"}


def main():
    (ROOT / "work/kge").mkdir(exist_ok=True)
    tr = json.load(open(ROOT / "work/truth.json"))
    rng = np.random.default_rng(0)
    drugs = np.array(tr["drugs"])
    held = sorted(rng.choice(drugs, size=int(0.2 * len(drugs)), replace=False).tolist())
    hs = set(held)
    kg = pd.read_csv(ROOT / "raw/primekg/kg.csv", dtype=str,
                     usecols=["relation", "x_id", "x_type", "y_id", "y_type"])
    kg = kg[~kg.relation.isin(DROP)]
    key = lambda t, i: t.replace("/", "_") + ":" + i  # noqa: E731
    h = [key(t, i) for t, i in zip(kg.x_type, kg.x_id)]
    t = [key(a, b) for a, b in zip(kg.y_type, kg.y_id)]
    df = pd.DataFrame({"h": h, "r": kg.relation.values, "t": t})
    is_dd = df.r.isin(["indication", "off-label use"])
    touch = df.h.isin({"drug:" + d for d in hs}) | df.t.isin({"drug:" + d for d in hs})
    removed = df[is_dd & touch]
    df = df[~(is_dd & touch)]
    print("training triples:", len(df), "| removed held-out indication/off-label rows:", len(removed))
    print(df.r.value_counts().to_string())
    df.to_csv(ROOT / "work/kge/train.tsv.gz", sep="\t", header=False, index=False)
    dd = pd.read_csv(ROOT / "work/drug_disease.csv", dtype=str)
    cand = sorted({"disease:" + d for d in dd.y_id.unique()})
    json.dump({"heldout": held, "candidates": cand}, open(ROOT / "work/kge/heldout.json", "w"))
    print("held-out drugs:", len(held), "| candidate disease nodes:", len(cand))


if __name__ == "__main__":
    main()
