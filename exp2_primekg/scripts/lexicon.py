"""Disease-name normaliser for LLM outputs: free-text condition name -> MeSH disease UIs in the universe.

Dictionary, in order of preference:
  1. MeSH disease descriptors (C and F03 trees): heading and entry terms;
  2. Mondo labels and EXACT synonyms of terms with a MeSH xref (mapped to those UIs);
  3. names of PrimeKG drug–disease nodes (mapped through work/disease_map.json).
Lookup tries a few surface variants (case, parentheses, plural, 'X, Y' inversion, leading qualifiers).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_QUAL = re.compile(r"^(treatment of|management of|prevention of|adjunctive treatment of|adjunct to|relief of|"
                   r"symptomatic relief of|the treatment of|chronic|acute|severe|moderate to severe|mild to moderate|"
                   r"moderate|mild|refractory|recurrent|adult|pediatric|paediatric)\s+")


def base(s: str) -> str:
    s = s.lower().strip().strip(".;:")
    s = re.sub(r"[‐-―]", "-", s)
    s = s.replace("’", "'").replace("'s ", "s ").replace("'s", "s")
    return re.sub(r"\s+", " ", s)


def variants(s: str):
    s = base(s)
    out = [s]
    s2 = re.sub(r"\s*\([^)]*\)", "", s).strip()
    out.append(s2)
    s3 = s2
    for _ in range(3):
        s3 = _QUAL.sub("", s3)
    out.append(s3)
    s4 = re.sub(r"\s+(in|of) (adults|children|patients|adolescents|infants)\b.*$", "", s3)
    out.append(s4)
    out.append(re.sub(r"\bhiv-[12]\b", "hiv", s4))
    for v in list(out):
        if v.endswith("s") and not v.endswith("ss") and not v.endswith("is"):
            out.append(v[:-1])
        else:
            out.append(v + "s")
        if "," in v:
            a, b = v.split(",", 1)
            out.append(f"{b.strip()} {a.strip()}")
    seen, res = set(), []
    for v in out:
        v = v.strip()
        if v and v not in seen:
            seen.add(v); res.append(v)
    return res


class Lexicon:
    def __init__(self):
        tr = json.load(open(ROOT / "work/truth.json"))
        self.universe = set(tr["disease_universe"])
        self.levels = []
        mesh = json.load(open(ROOT / "work/disease_name2ui.json"))
        self.levels.append({base(k): set(v) for k, v in mesh.items()})
        mondo = json.load(open(ROOT / "work/mondo_name2ui.json"))
        self.levels.append({base(k): set(v) for k, v in mondo.items()})
        node = json.load(open(ROOT / "work/node_name2ui.json"))
        self.levels.append({base(k): set(v) for k, v in node.items()})

    @lru_cache(maxsize=None)
    def lookup(self, name: str):
        """returns (uis in universe, status) with status in {'ok', 'outside', 'unmatched'}"""
        for lv in self.levels:
            for v in variants(name):
                if v in lv:
                    u = lv[v] & self.universe
                    return (tuple(sorted(u)), "ok") if u else ((), "outside")
        return (), "unmatched"


def build_mondo_names():
    """writes work/mondo_name2ui.json and work/node_name2ui.json"""
    import pandas as pd
    from build_mapping import parse_mondo, parse_mesh, RAW
    D = parse_mesh(RAW / "mapping/d2025.bin", "D")
    dis_ok = {ui for ui, r in D.items() if any(t.startswith("C") or t.startswith("F03") for t in r["tree"])}
    lift = json.load(open(ROOT / "work/lift.json"))
    xref, repl, mname, msyn, _ = parse_mondo(RAW / "mapping/mondo.obo")
    m2u = defaultdict(set)
    for i, uis in xref.items():
        u = set()
        for x in uis:
            if x in dis_ok:
                u |= set(lift.get(x, []))
        if not u:
            continue
        for n in [mname.get(i, "")] + sorted(msyn.get(i, ())):
            if n:
                m2u[base(n)] |= u
    json.dump({k: sorted(v) for k, v in m2u.items()}, open(ROOT / "work/mondo_name2ui.json", "w"))
    dm = json.load(open(ROOT / "work/disease_map.json"))
    dd = pd.read_csv(ROOT / "work/drug_disease.csv", dtype=str)
    n2u = defaultdict(set)
    for did, nm in dd[["y_id", "y_name"]].drop_duplicates().itertuples(index=False):
        n2u[base(nm)] |= set(dm[did])
    json.dump({k: sorted(v) for k, v in n2u.items() if v}, open(ROOT / "work/node_name2ui.json", "w"))
    print("mondo names", len(m2u), "node names", len(n2u))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    build_mondo_names()
    lx = Lexicon()
    for t in ["type 2 diabetes mellitus", "Hypertension", "rheumatoid arthritis", "Non-small cell lung cancer",
              "major depressive disorder", "Chronic obstructive pulmonary disease (COPD)", "HIV-1 infection",
              "moderate to severe plaque psoriasis", "acne vulgaris", "heart failure", "Schizophrenia",
              "Urinary tract infections", "Hodgkin's lymphoma", "angina pectoris", "Parkinson's disease"]:
        print(t, "->", lx.lookup(t))
