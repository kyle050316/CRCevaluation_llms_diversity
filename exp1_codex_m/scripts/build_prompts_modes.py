"""Alternative list mechanisms for the same (h,r) queries:
  text  - answer only from the frozen Wikipedia introduction
  mem   - answer from memory only (no introduction shown)

usage: python -I build_prompts_modes.py RAW_DIR WORK_DIR
"""
import json
import os
import sys

import pandas as pd

RAW, WORK = sys.argv[1], sys.argv[2]
DATA = f"{RAW}/codex_repo/data"
ents = json.load(open(f"{DATA}/entities/en/entities.json"))
rels = json.load(open(f"{DATA}/relations/en/relations.json"))
q = pd.read_json(f"{WORK}/queries.jsonl", lines=True)[["h", "r", "qid"]]
TAIL = ("List the values as entity names, one per line, most likely first, at most 20 lines, "
        "with no numbering and no explanations.")


def ext(h):
    p = f"{RAW}/extracts_en/extracts/{h}.txt"
    return open(p, encoding="utf-8").read().strip()[:1500] if os.path.exists(p) else ""


def text_prompt(h, r):
    e, rl = ents[h], rels[r]
    return (f"Entity: {e['label']}\n\nWikipedia introduction:\n\"\"\"\n{ext(h) or '(no introduction available)'}\n\"\"\"\n\n"
            f"Property: \"{rl['label']}\" ({rl.get('description', '')})\n\n"
            f"Question: according to the introduction above, what are the values of the property "
            f"\"{rl['label']}\" for {e['label']}? Use only information stated or directly implied by the "
            f"introduction, not outside knowledge. {TAIL} Answer NONE if the introduction gives no value.")


def mem_prompt(h, r):
    e, rl = ents[h], rels[r]
    return (f"Entity: {e['label']} ({e.get('description', '')})\n\n"
            f"Property: \"{rl['label']}\" ({rl.get('description', '')})\n\n"
            f"Question: from your own knowledge, what are the values of the property \"{rl['label']}\" "
            f"for {e['label']}? {TAIL} Include every value you think is likely correct. "
            "Answer NONE only if you cannot name any value.")


for mode, fn in [("text", text_prompt), ("mem", mem_prompt)]:
    out = q.assign(prompt=[fn(h, r) for h, r in zip(q.h, q.r)])
    out.to_json(f"{WORK}/queries_{mode}.jsonl", orient="records", lines=True, force_ascii=False)
    print(mode, len(out))
