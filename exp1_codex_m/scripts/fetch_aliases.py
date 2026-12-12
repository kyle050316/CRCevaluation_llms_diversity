"""Fetch English labels and aliases from Wikidata for the tail entities of the test pool.

usage: python -I fetch_aliases.py WORK_DIR
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

WORK = sys.argv[1]
te = pd.read_pickle(f"{WORK}/test_pool_scored.pkl")
ids = sorted(set(te.t))
out = {}
UA = {"User-Agent": "crc-eval-research-script/0.1 (academic; python-urllib)"}
for i in range(0, len(ids), 50):
    chunk = ids[i : i + 50]
    q = urllib.parse.urlencode(
        {"action": "wbgetentities", "ids": "|".join(chunk), "props": "labels|aliases",
         "languages": "en", "format": "json"}
    )
    req = urllib.request.Request(f"https://www.wikidata.org/w/api.php?{q}", headers=UA)
    for attempt in range(5):
        try:
            data = json.load(urllib.request.urlopen(req, timeout=60))
            break
        except Exception as e:  # noqa: BLE001
            print("retry", i, e)
            time.sleep(5 * (attempt + 1))
    for qid, ent in data.get("entities", {}).items():
        names = []
        lab = ent.get("labels", {}).get("en", {}).get("value")
        if lab:
            names.append(lab)
        names += [a["value"] for a in ent.get("aliases", {}).get("en", [])]
        out[qid] = names
    time.sleep(0.5)
json.dump(out, open(f"{WORK}/tail_aliases.json", "w"))
print(len(out), "entities;", sum(len(v) for v in out.values()), "names")
