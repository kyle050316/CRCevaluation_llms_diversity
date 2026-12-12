"""List C candidate: registered interventional trials from ClinicalTrials.gov (API v2), one query per drug.

Approved by the user on 2026-11-29 (pilot first). Resumable: finished drugs are skipped.
For each in-scope drug, searches interventions by drug name, keeps interventional studies, and stores only
NCT id, phases, intervention names / MeSH ids, condition MeSH ids.

writes work/trials/studies.jsonl  ({"drug", "nct", "phases", "intr_names", "intr_mesh", "cond_mesh"})
Drugs are visited in a fixed random order, so "python fetch_trials.py 200" is a random pilot of 200 drugs.
usage: python -I fetch_trials.py [max_drugs]
"""
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = ",".join([
    "protocolSection.identificationModule.nctId",
    "protocolSection.designModule.phases",
    "protocolSection.designModule.studyType",
    "protocolSection.armsInterventionsModule.interventions",
    "derivedSection.conditionBrowseModule.meshes",
    "derivedSection.interventionBrowseModule.meshes",
])


def get(params, tries=5):
    for k in range(tries):
        try:
            r = requests.get(API, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            time.sleep(2 ** k)
        except requests.RequestException:
            time.sleep(2 ** k)
    raise RuntimeError(f"failed: {params}")


def main(max_drugs=None):
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    out = ROOT / "work/trials/studies.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["drug"] for l in open(out)}
    import random
    order = sorted(tr["drugs"]); random.Random(0).shuffle(order)  # fixed random order: a pilot = the first n drugs
    drugs = [d for d in order if d not in done][: max_drugs]
    with open(out, "a") as f:
        for i, d in enumerate(drugs):
            name = dm[d]["name"]
            params = {"query.intr": f'"{name}"', "filter.advanced": "AREA[StudyType]INTERVENTIONAL",
                      "fields": FIELDS, "pageSize": 1000, "format": "json"}
            n, buf = 0, []
            while True:
                js = get(params)
                for s in js.get("studies", []):
                    ps, ds = s.get("protocolSection", {}), s.get("derivedSection", {})
                    iv = ps.get("armsInterventionsModule", {}).get("interventions", [])
                    cb, ib = ds.get("conditionBrowseModule", {}), ds.get("interventionBrowseModule", {})
                    buf.append(json.dumps({
                        "drug": d, "nct": ps.get("identificationModule", {}).get("nctId"),
                        "phases": ps.get("designModule", {}).get("phases", []),
                        "intr_names": [x.get("name", "") for x in iv] + sum([x.get("otherNames", []) for x in iv], []),
                        "intr_mesh": [m.get("id") for m in ib.get("meshes", [])],
                        "cond_mesh": [m.get("id") for m in cb.get("meshes", [])],
                    }) + "\n")
                    n += 1
                tok = js.get("nextPageToken")
                if not tok:
                    break
                params["pageToken"] = tok
                time.sleep(0.5)
            if n == 0:  # record drugs with no trials so they are not fetched again
                buf.append(json.dumps({"drug": d, "nct": None}) + "\n")
            f.writelines(buf)  # a drug is written only once all its pages are in
            f.flush()
            if i % 50 == 0:
                print(f"{i + 1}/{len(drugs)} drugs, last {name}: {n} studies", flush=True)
            time.sleep(0.5)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
