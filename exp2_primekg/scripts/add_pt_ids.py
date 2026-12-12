"""v2 drug ids for PubTator: add to work/drug_map.json, for every in-scope drug, the MeSH ids that PubTator3 uses.

v1 matched each DrugBank name to one MeSH id (MeSH 2025). PubTator3 normalises chemicals with an older MeSH, so a
drug whose supplementary concept became a descriptor after that (cefprozil, ramucirumab, ...) never matched. Here each
drug name is looked up with the PubTator3 entity autocomplete API; chemical entries whose name or synonym equals the
drug name (case-insensitive) add their MeSH id. The result goes to a separate field "pt_mesh" (= mesh + PubTator ids),
used only to read PubTator relations (build_bx.py, build_bx_split.py); "mesh" and the truth are unchanged.
Drugs with no PubTator3 entity at all are reported; no id can bring them into the PubTator lists.

The lookup uses only drug names, never the truth. Responses are cached in work/v2/pt_autocomplete.jsonl.
usage: python -I add_pt_ids.py
"""
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "work/v2/pt_autocomplete.jsonl"
URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/entity/autocomplete/"


def lookup(todo, dm):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a") as f:
        for d in todo:
            res = None
            for t in range(5):
                try:
                    r = requests.get(URL, params={"query": dm[d]["name"], "limit": 10}, timeout=30)
                    if r.status_code == 200:
                        res = r.json()
                        break
                except requests.RequestException:
                    pass
                time.sleep(2 * (t + 1))
            f.write(json.dumps({"drug": d, "name": dm[d]["name"], "res": res}) + "\n")
            f.flush()
            time.sleep(0.4)


def exact_ids(name, res):
    q = name.lower()
    out = set()
    for x in res or []:
        if x.get("biotype") != "chemical" or x.get("db") != "ncbi_mesh":
            continue
        m = x.get("match", "").lower()
        if x["name"].lower() == q or m in (f"matched on name <m>{q}</m>", f"matched on synonyms <m>{q}</m>"):
            out.add(x["db_id"])
    return out


def main():
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    have = {json.loads(l)["drug"] for l in open(CACHE)} if CACHE.exists() else set()
    lookup([d for d in tr["drugs"] if d not in have], dm)
    cache = {}
    for l in open(CACHE):
        r = json.loads(l)
        cache[r["drug"]] = r["res"]
    n_new, n_none, failed, none_names, new_names = 0, 0, 0, [], []
    for d in tr["drugs"]:
        res = cache.get(d)
        if res is None:
            failed += 1
        ids = exact_ids(dm[d]["name"], res)
        extra = ids - set(dm[d]["mesh"])
        dm[d]["pt_mesh"] = sorted(set(dm[d]["mesh"]) | ids)
        if extra:
            n_new += 1
            new_names.append(f"{dm[d]['name']} {dm[d]['mesh']} + {sorted(extra)}")
        if res == [] or (res and not any(x.get("biotype") == "chemical" for x in res)):
            n_none += 1
            none_names.append(dm[d]["name"])
    json.dump(dm, open(ROOT / "work/drug_map.json", "w"), indent=0)
    print(f"drugs {len(tr['drugs'])}: extra PubTator ids for {n_new}; no PubTator chemical entity for {n_none}; "
          f"lookups failed {failed}")
    print("extra ids:", new_names)
    print("no PubTator entity:", none_names)


if __name__ == "__main__":
    main()
