"""Parse LLM nominations, link them to the query's candidate tails, verify with hidden labels.

usage: python -I link_lists.py RAW_DIR WORK_DIR OUT_PKL NAME=OUTPUT_JSONL [NAME=OUTPUT_JSONL ...]
Writes items with columns R_<NAME> (1 = verified true fact nominated by that list).
"""
import json
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

RAW, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
lists = dict(a.split("=", 1) for a in sys.argv[4:])
ents = json.load(open(f"{RAW}/codex_repo/data/entities/en/entities.json"))
aliases = json.load(open(f"{WORK}/tail_aliases.json"))
items = pd.read_pickle(f"{WORK}/items.pkl").reset_index(drop=True)


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^the ", "", s)


def parse(text):
    names = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)]|[a-z][.)])\s*", "", line)   # bullets / numbering
        line = re.sub(r"\*\*", "", line)
        line = re.sub(r"\s*\(.*?\)\s*", " ", line)                           # parenthetical notes
        line = re.split(r"\s+[-–—:]\s+|:\s", line)[0]              # trailing explanation
        line = line.strip(" .,;\"'")
        if not line or line.upper() == "NONE" or len(line) > 80:
            continue
        names.append(line)
    return names


cand = {}  # qid -> list of (item index, set of normalised names)
for (h, r), grp in items.groupby(["h", "r"]):
    cand[f"{h}|{r}"] = [
        (i, {norm(n) for n in [ents[t]["label"]] + aliases.get(t, []) if norm(n)})
        for i, t in zip(grp.index, grp.t)
    ]

stats, fuzzy_log = {}, []
for name, path in lists.items():
    out = [json.loads(l) for l in open(path)]
    R = np.zeros(len(items))
    wrong = np.zeros(len(items))
    rank = np.zeros(len(items))   # 1-based position of the first nomination of this candidate (0 = not nominated)
    nl = np.zeros(len(items))
    n_names = n_in_pool = n_fuzzy = n_trunc = n_none = 0
    undetermined = []
    for o in out:
        names = parse(o["text"])
        for i, _ in cand[o["qid"]]:
            nl[i] = len(names)
        n_trunc += o["finish"] == "length"
        n_none += len(names) == 0
        n_names += len(names)
        for pos, raw in enumerate(names, 1):
            nn = norm(raw)
            best, best_sc, exact = None, 0, False
            for i, cset in cand[o["qid"]]:
                if nn in cset:
                    best, best_sc, exact = i, 100, True
                    break
                sc = max((fuzz.token_sort_ratio(nn, c) for c in cset), default=0)
                if len(nn) > 3 and sc >= 92 and sc > best_sc:
                    best, best_sc = i, sc
            if best is None:
                undetermined.append((o["qid"], raw))
                continue
            n_in_pool += 1
            if not exact:
                n_fuzzy += 1
                fuzzy_log.append((name, o["qid"], raw, ents[items.t[best]]["label"], best_sc))
            if rank[best] == 0:
                rank[best] = pos
            if items.label[best] == 1:
                R[best] = 1
            else:
                wrong[best] = 1
    items[f"R_{name}"] = R
    items[f"W_{name}"] = wrong
    items[f"RK_{name}"] = rank   # label-free: known before verification
    items[f"NL_{name}"] = nl     # label-free: how many names the list gave for this (h, r)
    pd.DataFrame(undetermined, columns=["qid", "name"]).to_csv(f"{OUT}.undetermined_{name}.csv", index=False)
    stats[name] = dict(queries=len(out), truncated=n_trunc, empty=n_none, names=n_names,
                       linked_in_pool=n_in_pool, fuzzy_links=n_fuzzy,
                       true_captured=int(R.sum()), wrong_in_pool=int(wrong.sum()),
                       undetermined=len(undetermined))
items.to_pickle(OUT)
print(pd.DataFrame(stats).T.to_string())
pd.DataFrame(fuzzy_log, columns=["list", "qid", "nominated", "linked_label", "score"]).to_csv(
    f"{OUT}.fuzzy_links.csv", index=False)
