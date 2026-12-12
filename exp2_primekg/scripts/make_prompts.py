"""Step 4b: prompts for the LLM lists and the LLM builders.

kinds
  mem      : drug name only -> approved indications (list; also used by LLM builders)
  mem_wide : drug name only -> all diseases the drug is used to treat, including off-label (builder variant)
  read     : drug name + up to 10 retrieved abstracts per prompt -> conditions the abstracts report it treats
writes work/prompts_<kind>.jsonl with {qid, drug, prompt}
v1 cut every abstract at 1,200 characters, which removed 27% of the text (often the conclusion); v2 (default) keeps
whole abstracts. MAX_CHARS=1200 in the environment reproduces v1.
usage: python -I make_prompts.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FMT = "Answer with a JSON array of strings only, for example [\"hypertension\", \"heart failure\"]. Use [] if there are none."

MEM = ("Drug: {name}\n\nList the diseases or medical conditions for which this drug has an approved indication "
       "(for example from the FDA or EMA label). Use standard disease names, one condition per item, without dosage, "
       "line of therapy or patient-population details. If you do not know this drug, return [].\n" + FMT)
MEM_WIDE = ("Drug: {name}\n\nList all diseases or medical conditions that this drug is used to treat, including approved, "
            "off-label and well-established uses. Use standard disease names, one condition per item, without dosage "
            "or patient-population details. If you do not know this drug, return [].\n" + FMT)
READ = ("Drug: {name}\n\nBelow are PubMed abstracts that mention this drug.\n\n{docs}\n\n"
        "Based only on these abstracts, list the diseases or medical conditions that the abstracts report this drug "
        "is used to treat or is effective against. Do not list adverse effects, diseases caused by the drug, or "
        "conditions mentioned only as background. Use standard disease names, one condition per item.\n" + FMT)


def main(kinds=("mem", "read"), per_prompt=10, max_chars=int(os.environ.get("MAX_CHARS", "0")) or None):
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    for kind, tmpl in [("mem", MEM), ("mem_wide", MEM_WIDE)] if "mem" in kinds else []:
        with open(ROOT / f"work/prompts_{kind}.jsonl", "w") as f:
            for db in tr["drugs"]:
                f.write(json.dumps({"qid": db, "drug": db, "prompt": tmpl.format(name=dm[db]["name"])}) + "\n")
    if "read" not in kinds:
        return
    abst = {}
    for l in open(ROOT / "work/abstracts/abstracts.jsonl"):
        a = json.loads(l); abst[a["pmid"]] = a
    n = 0
    with open(ROOT / "work/prompts_read.jsonl", "w") as f:
        for l in open(ROOT / "work/abstracts/search.jsonl"):
            s = json.loads(l)
            docs = [abst[p] for p in s["pmids"] if p in abst and abst[p]["abstract"]]
            for j in range(0, len(docs), per_prompt):
                chunk = docs[j:j + per_prompt]
                text = "\n\n".join(f"[{k + 1}] {d['title']}\n{d['abstract'][:max_chars]}" for k, d in enumerate(chunk))
                f.write(json.dumps({"qid": f"{s['drug']}#{j // per_prompt}", "drug": s["drug"],
                                    "pmids": [d["pmid"] for d in chunk],
                                    "prompt": READ.format(name=dm[s["drug"]]["name"], docs=text)}) + "\n")
                n += 1
    print("read prompts:", n)


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("mem", "read"))
