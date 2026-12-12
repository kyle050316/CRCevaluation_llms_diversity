"""Step 1: map PrimeKG drugs (DrugBank) and diseases (Mondo) to MeSH, build the truth set at the
(DrugBank id, MeSH disease UI) level, and report coverage.

Diseases: Mondo xrefs to MESH (obsolete Mondo ids follow replaced_by). A grouped PrimeKG node
("1200_1134_...") takes the union over its members.
Drugs: exact (case-insensitive) name match of the DrugBank name to MeSH descriptor headings / entry terms
and supplementary-concept names / synonyms. Descriptors outside the D (chemicals and drugs) tree are ignored.

writes work/mesh_names.json, work/drug_map.json, work/disease_map.json, work/truth.json
usage: python -I build_mapping.py
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
LIFT_DEPTH = int(os.environ.get("LIFT_DEPTH", "4"))


def make_lift(D, C, depth=LIFT_DEPTH):
    """disease UI -> set of MeSH descriptor UIs at tree depth <= depth (supplementary concepts go through HM)"""
    tree2ui = {t: ui for ui, r in D.items() for t in r["tree"]}

    def lift_d(ui):
        r = D.get(ui)
        if r is None:
            return set()
        out = set()
        for t in r["tree"]:
            if t.startswith("C") or t.startswith("F03"):
                out.add(tree2ui.get(".".join(t.split(".")[:depth]), ui))
        return out

    def lift(ui):
        if ui in D:
            return lift_d(ui)
        if ui in C:
            return set().union(*[lift_d(h) for h in C[ui]["hm"]]) if C[ui]["hm"] else set()
        return set()
    return lift


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    s = re.sub(r"[‐-―]", "-", s)
    return re.sub(r"\s+", " ", s)


def parse_mesh(path, rectype):
    recs = []
    cur = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line == "*NEWRECORD":
            if cur:
                recs.append(cur)
            cur = defaultdict(list)
            continue
        if " = " in line:
            k, v = line.split(" = ", 1)
            cur[k].append(v)
    if cur:
        recs.append(cur)
    out = {}
    for r in recs:
        ui = r["UI"][0]
        if rectype == "D":
            names = r["MH"] + [e.split("|")[0] for e in r.get("ENTRY", []) + r.get("PRINT ENTRY", [])]
            out[ui] = {"name": r["MH"][0], "names": names, "tree": r.get("MN", []), "rn": r.get("RN", [])}
        else:
            names = r["NM"] + [e.split("|")[0] for e in r.get("SY", [])]
            out[ui] = {"name": r["NM"][0], "names": names, "hm": [h.lstrip("*").split("-")[0] for h in r.get("HM", [])],
                       "rn": r.get("RN", [])}
    return out


def parse_mondo(path):
    xref, repl, name = defaultdict(set), {}, {}
    syn, parents = defaultdict(set), defaultdict(set)
    cur = None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line == "[Term]":
            cur = None
            continue
        if line.startswith("id: MONDO:"):
            cur = int(line[len("id: MONDO:"):])
        elif cur is None:
            continue
        elif line.startswith("name: "):
            name[cur] = line[6:]
        elif line.startswith("xref: MESH:"):
            ui = line.split()[1][5:]
            xref[cur].add(ui)
        elif line.startswith("replaced_by: MONDO:"):
            repl[cur] = int(line.split("MONDO:")[1])
        elif line.startswith("synonym: ") and " EXACT" in line:
            syn[cur].add(line.split('"')[1])
        elif line.startswith("is_a: MONDO:"):
            parents[cur].add(int(line.split()[1][6:]))
    return xref, repl, name, syn, parents


def clean_disease_name(s):
    s = norm(s)
    s = re.sub(r"\s*\((disease|disorder)\)$", "", s)
    s = re.sub(r",? susceptibility to$|,? susceptibility$", "", s)
    return s.strip()


def main():
    D = parse_mesh(RAW / "mapping/d2025.bin", "D")
    C = parse_mesh(RAW / "mapping/c2025.bin", "C")
    print("MeSH descriptors", len(D), "supplementary", len(C))
    json.dump({ui: r["name"] for ui, r in {**D, **C}.items()}, open(ROOT / "work/mesh_names.json", "w"))
    # name index for drugs: chemical descriptors (tree D) and all supplementary chemical concepts
    name2ui = defaultdict(set)
    for ui, r in D.items():
        if any(t.startswith("D") for t in r["tree"]):
            for n in r["names"]:
                name2ui[norm(n)].add(ui)
    for ui, r in C.items():
        for n in r["names"]:
            name2ui[norm(n)].add(ui)
    # disease name index (C and F03 trees) for LLM outputs later
    lift = make_lift(D, C)
    dis_name2ui = defaultdict(set)
    for ui, r in D.items():
        if any(t.startswith("C") or t.startswith("F03") for t in r["tree"]):
            for n in r["names"]:
                dis_name2ui[norm(n)] |= lift(ui)
    lift_all = {ui: sorted(lift(ui)) for ui in D if lift(ui)}
    lift_all.update({ui: sorted(lift(ui)) for ui in C if lift(ui)})
    json.dump(lift_all, open(ROOT / "work/lift.json", "w"))
    json.dump({k: sorted(v) for k, v in dis_name2ui.items()}, open(ROOT / "work/disease_name2ui.json", "w"))
    json.dump({k: sorted(v) for k, v in name2ui.items()}, open(ROOT / "work/chem_name2ui.json", "w"))

    dd = pd.read_csv(ROOT / "work/drug_disease.csv", dtype=str)
    xref, repl, mname, msyn, mpar = parse_mondo(RAW / "mapping/mondo.obo")
    dis_ok = {ui for ui, r in D.items() if any(t.startswith("C") or t.startswith("F03") for t in r["tree"])}

    def cur_id(i):
        seen = set()
        while i in repl and i not in seen:
            seen.add(i); i = repl[i]
        return i

    def by_xref(ids):
        uis = set().union(*[xref.get(i, set()) for i in ids]) if ids else set()
        d = {u for u in uis if u in dis_ok}
        return d if d else {u for u in uis if u.startswith("C")}

    def by_name(names):
        out = set()
        for n in names:
            out |= set(dis_name2ui.get(clean_disease_name(n), ()))
        return out

    dis_map, how = {}, {}
    for did, dname in dd[["y_id", "y_name"]].drop_duplicates().itertuples(index=False):
        ids = [cur_id(int(p)) for p in did.split("_")]
        grouped = len(ids) > 1
        steps = ([("name", lambda: by_name([dname]))] if grouped else []) + [
            ("xref", lambda: by_xref(ids)),
            ("name", lambda: by_name([dname] + [mname.get(i, "") for i in ids])),
            ("synonym", lambda: by_name([s for i in ids for s in msyn.get(i, ())])),
        ]
        uis, tag = set(), "none"
        for t, f in steps:
            uis = f()
            if uis:
                tag = t
                break
        if not uis:  # nearest ancestor with a MeSH disease xref (up to 3 is_a steps)
            frontier = set(ids)
            for k in range(3):
                frontier = {p for i in frontier for p in mpar.get(i, ())}
                uis = by_xref(list(frontier))
                if uis:
                    tag = f"ancestor{k + 1}"
                    break
        lifted = set()
        for u in uis:
            lifted |= lift(u)
        dis_map[did] = sorted(lifted)
        how[did] = tag
    drug_map = {}
    for dbid, nm in dd[["x_id", "x_name"]].drop_duplicates().itertuples(index=False):
        drug_map[dbid] = {"name": nm, "mesh": sorted(name2ui.get(norm(nm), set()))}

    # truth at (DrugBank, MeSH disease UI)
    sets = {"indication": set(), "contraindication": set(), "off-label use": set()}
    node_pairs = {k: 0 for k in sets}; node_mapped = {k: 0 for k in sets}
    for rel, dbid, did in dd[["relation", "x_id", "y_id"]].drop_duplicates().itertuples(index=False):
        node_pairs[rel] += 1
        if drug_map[dbid]["mesh"] and dis_map[did]:
            node_mapped[rel] += 1
            for ui in dis_map[did]:
                sets[rel].add((dbid, ui))
    # a MeSH pair that is both an indication and a contraindication / off-label (different Mondo nodes) is ambiguous
    amb = sets["indication"] & (sets["contraindication"] | sets["off-label use"])
    T = sets["indication"] - amb
    NEG = sets["contraindication"] - sets["indication"]
    OFF = sets["off-label use"] | amb
    ind = dd[dd.relation == "indication"]
    n_drugs = ind.x_id.nunique(); n_dis = ind.y_id.nunique()
    m_drugs = sum(1 for d in ind.x_id.unique() if drug_map[d]["mesh"])
    m_dis = sum(1 for d in ind.y_id.unique() if dis_map[d])
    print(f"indication drugs mapped {m_drugs}/{n_drugs}, diseases mapped {m_dis}/{n_dis}")
    print("node-level pairs:", node_pairs, "with both ends mapped:", node_mapped)
    print(f"MeSH-level: indications {len(T)} (ambiguous dropped {len(amb)}), contraindications {len(NEG)}, off-label {len(OFF)}")
    drugs_T = sorted({d for d, _ in T})
    dis_universe = sorted({u for v in dis_map.values() for u in v})
    print("drugs with >=1 indication:", len(drugs_T), "| disease UIs in PrimeKG drug–disease edges:", len(dis_universe))
    unmapped = [drug_map[d]["name"] for d in ind.x_id.unique() if not drug_map[d]["mesh"]]
    print("unmapped drug examples:", unmapped[:25])
    multi = sum(1 for d in drugs_T if len(drug_map[d]["mesh"]) > 1)
    print("drugs with >1 MeSH id:", multi)
    hw = pd.Series({d: how[d] for d in ind.y_id.unique()}).value_counts().to_dict()
    print("indication disease nodes by mapping route:", hw)
    pairs_by = ind.y_id.map(how).value_counts().to_dict()
    print("indication pairs by mapping route:", pairs_by)
    nui = pd.Series({d: len(dis_map[d]) for d in ind.y_id.unique()}).value_counts().sort_index().to_dict()
    print("MeSH UIs per indication disease node:", nui)
    json.dump(drug_map, open(ROOT / "work/drug_map.json", "w"), indent=0)
    json.dump(dis_map, open(ROOT / "work/disease_map.json", "w"))
    json.dump({"T": sorted(T), "NEG": sorted(NEG), "OFF": sorted(OFF), "drugs": drugs_T, "disease_universe": dis_universe},
              open(ROOT / "work/truth.json", "w"))


if __name__ == "__main__":
    main()
