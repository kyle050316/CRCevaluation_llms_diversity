"""Build the item table (pool triples + covariates Z) and the (h,r) query prompts.

usage: python -I build_features.py RAW_DIR WORK_DIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd

RAW, WORK = sys.argv[1], sys.argv[2]
DATA = f"{RAW}/codex_repo/data"
EXTRACTS = f"{RAW}/extracts_en/extracts"

te = pd.read_pickle(f"{WORK}/test_pool_scored.pkl")
te["g"] = te["pred_s_fwd"].astype(int)          # target model decision (fixed)
te["g_score"] = te["s_fwd"] - te["thr_s_fwd"]   # margin, used only in simulations
train = pd.read_csv(f"{DATA}/triples/codex-m/train.txt", sep="\t", header=None,
                    names=["h", "r", "t"], dtype=str)

ents = json.load(open(f"{DATA}/entities/en/entities.json"))
rels = json.load(open(f"{DATA}/relations/en/relations.json"))
e2t = json.load(open(f"{DATA}/types/entity2types.json"))
tlab = json.load(open(f"{DATA}/types/en/types.json"))


def extract(q):
    p = f"{EXTRACTS}/{q}.txt"
    return open(p, encoding="utf-8").read().strip() if os.path.exists(p) else ""


# --- covariates -------------------------------------------------------------
deg = pd.concat([train.h, train.t]).value_counts()
hr_fan = train.groupby(["h", "r"]).size()
type_freq = pd.Series([t for q in set(te.h) | set(te.t) for t in e2t.get(q, [])]).value_counts()


def main_type(q):
    ts = e2t.get(q, [])
    return max(ts, key=lambda t: type_freq.get(t, 0)) if ts else "none"


te["deg_h"] = np.log1p(te.h.map(deg).fillna(0))
te["deg_t"] = np.log1p(te.t.map(deg).fillna(0))
te["fan_hr"] = np.log1p([hr_fan.get((h, r), 0) for h, r in zip(te.h, te.r)])
te["type_h"] = te.h.map(main_type)
te["type_t"] = te.t.map(main_type)
te["n_cand"] = te.groupby(["h", "r"]).t.transform("size")

ext = {q: extract(q) for q in set(te.h) | set(te.t)}
aliases = json.load(open(f"{WORK}/tail_aliases.json"))


def mentioned(name_list, text):
    low = text.lower()
    return int(any(len(n) > 2 and n.lower() in low for n in name_list))


te["cov_t_in_h"] = [mentioned([ents[t]["label"]] + aliases.get(t, []), ext[h]) for h, t in zip(te.h, te.t)]
te["cov_h_in_t"] = [mentioned([ents[h]["label"]], ext[t]) for h, t in zip(te.h, te.t)]
te["len_ext_h"] = np.log1p([len(ext[h]) for h in te.h])
te.to_pickle(f"{WORK}/items.pkl")

# --- prompts (one per distinct (h,r) query; the LLM never sees candidates) --
MAX_CHARS = 1500
q = te[["h", "r"]].drop_duplicates().reset_index(drop=True)
q["qid"] = [f"{h}|{r}" for h, r in zip(q.h, q.r)]


def prompt(h, r):
    e, rl = ents[h], rels[r]
    text = ext[h][:MAX_CHARS] or "(no introduction available)"
    # v2 prompt: plain question; v1 ("List every entity X for which ... is true / If you know
    # none, write NONE") made Qwen answer NONE for 32% of pilot queries.
    return (
        f"Entity: {e['label']} ({e.get('description', '')})\n\n"
        f"Wikipedia introduction:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Property: \"{rl['label']}\" ({rl.get('description', '')})\n\n"
        f"Question: what are the values of the property \"{rl['label']}\" for {e['label']}? "
        "Use the introduction and your own background knowledge. "
        "List the values as entity names, one per line, most likely first, at most 20 lines, "
        "with no numbering and no explanations. Include every value you think is likely correct. "
        "Answer NONE only if you cannot name any value."
    )


q["prompt"] = [prompt(h, r) for h, r in zip(q.h, q.r)]
q.to_json(f"{WORK}/queries.jsonl", orient="records", lines=True, force_ascii=False)

print("items", len(te), "positives", int(te.label.sum()), "g positives", int(te.g.sum()),
      "TP", int((te.g & te.label).sum()))
print("queries", len(q), "| extract missing for heads:", sum(ext[h] == "" for h in set(te.h)))
print("tail named in head extract (positives):", te[te.label == 1].cov_t_in_h.mean().round(3))
print(q.prompt.iloc[0])
