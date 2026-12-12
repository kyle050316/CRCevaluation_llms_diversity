"""Inputs for LLM confidence scoring of every pool candidate (no labels used).

usage: python -I build_score_prompts.py RAW_DIR LINKED_PKL OUT_JSONL
"""
import json
import sys

import pandas as pd

RAW, PKL, OUT = sys.argv[1:4]
D = f"{RAW}/codex_repo/data"
ents = json.load(open(f"{D}/entities/en/entities.json"))
rels = json.load(open(f"{D}/relations/en/relations.json"))
items = pd.read_pickle(PKL).reset_index(drop=True)
with open(OUT, "w") as f:
    for i, (h, r, t) in enumerate(zip(items.h, items.r, items.t)):
        f.write(json.dumps({
            "i": i, "h_label": ents[h]["label"], "h_desc": ents[h].get("description", ""),
            "r_label": rels[r]["label"], "r_desc": rels[r].get("description", ""),
            "t_label": ents[t]["label"], "t_desc": ents[t].get("description", "")}, ensure_ascii=False) + "\n")
print(len(items), "rows")
