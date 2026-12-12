"""Parse LLM generations into (drug, MeSH disease) pair sets.

usage: python -I parse_llm.py RAW_JSONL OUT_JSON
Each generation should be a JSON array of condition names; a lenient fallback splits a bracketed list or lines.
Names are normalised with lexicon.Lexicon. Pairs outside the universe or on off-label pairs are dropped.
OUT_JSON: {"pairs": [[drug, ui], ...], "stats": {...}, "names": {drug: [[name, status, uis], ...]}}
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from lexicon import Lexicon  # noqa: E402


def parse_names(text: str):
    t = text.strip()
    t = re.sub(r"^```(json)?|```$", "", t, flags=re.M).strip()
    m = re.search(r"\[.*\]", t, flags=re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return [str(x) for x in v if isinstance(x, (str, int, float))]
        except json.JSONDecodeError:
            return [s.strip().strip('"').strip("'") for s in m.group(0)[1:-1].split(",") if s.strip()]
    return [l.strip("-*• \t").strip() for l in t.splitlines() if l.strip()]


def main(raw, out):
    lx = Lexicon()
    tr = json.load(open(ROOT / "work/truth.json"))
    off = {tuple(p) for p in tr["OFF"]}
    drugs = set(tr["drugs"])
    pairs, st, names = set(), Counter(), {}
    for l in open(raw):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        d = r["drug"]
        if d not in drugs:
            continue
        st["generations"] += 1
        st["truncated"] += r.get("finish") == "length"
        rec = names.setdefault(d, [])
        for n in parse_names(r["text"]):
            uis, s = lx.lookup(n)
            st[f"names_{s}"] += 1
            rec.append([n, s, list(uis)])
            for u in uis:
                if (d, u) in off:
                    st["dropped_offlabel"] += 1
                    continue
                pairs.add((d, u))
    nn = sum(v for k, v in st.items() if k.startswith("names_"))
    st["pairs"] = len(pairs)
    st["match_rate"] = st["names_ok"] / max(nn, 1)
    T = {tuple(p) for p in tr["T"]}
    st["in_T"] = len(pairs & T)
    st["coverage_T"] = st["in_T"] / len(T)
    st["precision_T"] = st["in_T"] / max(len(pairs), 1)
    json.dump({"pairs": sorted(pairs), "stats": dict(st), "names": names}, open(out, "w"))
    print(Path(raw).name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
