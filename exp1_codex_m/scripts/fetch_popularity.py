"""Entity popularity from Wikidata: number of sitelinks (Wikipedia language editions etc.) for every head and
tail in the pool.  Public metadata, no labels.

usage: python -I fetch_popularity.py LINKED_PKL OUT_JSON
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

PKL, OUT = sys.argv[1:3]
items = pd.read_pickle(PKL)
ids = sorted(set(items.h) | set(items.t))
UA = {"User-Agent": "crc-eval-research-script/0.1 (academic; python-urllib)"}
out = {}
for i in range(0, len(ids), 50):
    chunk = ids[i:i + 50]
    q = urllib.parse.urlencode({"action": "wbgetentities", "ids": "|".join(chunk), "props": "sitelinks",
                                "format": "json"})
    req = urllib.request.Request(f"https://www.wikidata.org/w/api.php?{q}", headers=UA)
    data = {}
    for attempt in range(6):
        try:
            data = json.load(urllib.request.urlopen(req, timeout=60))
            break
        except Exception as e:  # noqa: BLE001
            print("retry", i, e, flush=True)
            time.sleep(5 * (attempt + 1))
    for qid, ent in data.get("entities", {}).items():
        sl = ent.get("sitelinks", {})
        out[qid] = {"n_sitelinks": len(sl), "n_wiki": sum(1 for k in sl if k.endswith("wiki") and k != "commonswiki")}
    time.sleep(0.3)
json.dump(out, open(OUT, "w"))
print(len(ids), "ids;", len(out), "fetched")
