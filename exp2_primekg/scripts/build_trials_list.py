"""List C from ClinicalTrials.gov records (work/trials/studies.jsonl, from fetch_trials.py).

A study counts for drug d if one of d's MeSH ids is among the study's intervention MeSH ids, or d's name appears in an
intervention name. Its conditions (MeSH ids from the registry's own condition browse module) are lifted to MeSH
depth 4 as for every other list. No NLP or LLM is involved.

writes work/lists/CT.json  (all interventional trials)
       work/lists/CT2.json (phase 2, 3 or 4 only)
       work/trials/drug_trials.csv, work/trials/dis_trials.csv (drug- and disease-level trial counts, usable in Z)
usage: python -I build_trials_list.py
"""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    lift = json.load(open(ROOT / "work/lift.json"))
    dis_u = set(tr["disease_universe"]); T = {tuple(p) for p in tr["T"]}
    pairs = {"CT": set(), "CT2": set()}
    drug_n, dis_n = defaultdict(set), defaultdict(set)
    drugs_seen, kept, total = set(), 0, 0
    for l in open(ROOT / "work/trials/studies.jsonl"):
        s = json.loads(l)
        d = s["drug"]; drugs_seen.add(d)
        if not s.get("nct"):
            continue
        total += 1
        mesh = set(dm[d]["mesh"]); name = dm[d]["name"].lower()
        if not (mesh & set(s["intr_mesh"]) or any(name in x.lower() for x in s["intr_names"])):
            continue
        kept += 1
        late = any(p in ("PHASE2", "PHASE3", "PHASE4") for p in s["phases"])
        drug_n[d].add(s["nct"])
        for ui in s["cond_mesh"]:
            for dl in lift.get(ui, ()):
                if dl in dis_u:
                    dis_n[dl].add(s["nct"])
                    pairs["CT"].add((d, dl))
                    if late:
                        pairs["CT2"].add((d, dl))
    for k, ps in pairs.items():
        inT = ps & T
        json.dump({"pairs": sorted(map(list, ps)), "stats": {"drugs_queried": len(drugs_seen), "pairs": len(ps),
                                                             "in_T": len(inT)}},
                  open(ROOT / f"work/lists/{k}.json", "w"))
        Tq = {p for p in T if p[0] in drugs_seen}
        print(f"{k}: {len(ps)} pairs, {len(inT)} in T; coverage of T for the {len(drugs_seen)} queried drugs "
              f"{len(inT) / max(len(Tq), 1):.3f}, precision {len(inT) / max(len(ps), 1):.3f}")
    print(f"studies {total}, kept after the drug check {kept}")
    pd.DataFrame({"drug": list(drug_n), "n_trials": [len(v) for v in drug_n.values()]}).to_csv(
        ROOT / "work/trials/drug_trials.csv", index=False)
    pd.DataFrame({"dis": list(dis_n), "n_trials": [len(v) for v in dis_n.values()]}).to_csv(
        ROOT / "work/trials/dis_trials.csv", index=False)


if __name__ == "__main__":
    main()
