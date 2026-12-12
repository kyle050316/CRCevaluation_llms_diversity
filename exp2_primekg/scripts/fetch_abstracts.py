"""Step 4a: retrieve up to K PubMed abstracts per in-scope drug (NCBI E-utilities, relevance order).

Query per drug: "<name>"[Title/Abstract] AND hasabstract AND (therapeutic use[Subheading] OR drug therapy[Subheading]).
The query uses only the drug name and NLM indexing, never the truth or the PubTator relations.
Resumable. writes work/abstracts/search.jsonl (drug -> pmids) and work/abstracts/abstracts.jsonl (pmid -> title, abstract)
usage: python -I fetch_abstracts.py [K]
"""
from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import threading
from concurrent.futures import ThreadPoolExecutor

import requests

_lock = threading.Lock()
_last = [0.0]


def throttle(gap=0.36):
    """at most ~3 requests per second across threads (NCBI limit without an API key)"""
    with _lock:
        wait = _last[0] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/abstracts"
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BASE = {"tool": "crc_kg_eval", "db": "pubmed"}


def get(url, params, tries=5):
    for t in range(tries):
        throttle()
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (t + 1))
    raise RuntimeError(f"failed: {url} {params}")


def main(K=20):
    OUT.mkdir(parents=True, exist_ok=True)
    tr = json.load(open(ROOT / "work/truth.json"))
    dm = json.load(open(ROOT / "work/drug_map.json"))
    spath = OUT / "search.jsonl"
    done = {json.loads(l)["drug"] for l in open(spath)} if spath.exists() else set()
    todo_d = [db for db in tr["drugs"] if db not in done]

    def search(db):
        name = dm[db]["name"]
        term = f'"{name}"[Title/Abstract] AND hasabstract AND (therapeutic use[Subheading] OR drug therapy[Subheading])'
        r = get(f"{EU}/esearch.fcgi", {**BASE, "term": term, "retmax": K, "sort": "relevance", "retmode": "json"})
        js = r.json()["esearchresult"]
        return {"drug": db, "name": name, "count": int(js.get("count", 0)), "pmids": js.get("idlist", [])}

    with open(spath, "a") as f, ThreadPoolExecutor(max_workers=3) as ex:
        for i, rec in enumerate(ex.map(search, todo_d)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 200 == 0:
                print("search", i, "of", len(todo_d), flush=True)
    pm = []
    for l in open(spath):
        pm += json.loads(l)["pmids"]
    apath = OUT / "abstracts.jsonl"
    have = {json.loads(l)["pmid"] for l in open(apath)} if apath.exists() else set()
    todo = sorted(set(pm) - have)
    print("abstracts to fetch:", len(todo), flush=True)
    with open(apath, "a") as f:
        for j in range(0, len(todo), 200):
            r = get(f"{EU}/efetch.fcgi", {**BASE, "id": ",".join(todo[j:j + 200]), "retmode": "xml"})
            root = ET.fromstring(r.content)
            for art in root.iter("PubmedArticle"):
                pmid = art.findtext(".//PMID")
                title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
                abst = " ".join("".join(a.itertext()) for a in art.findall(".//Abstract/AbstractText"))
                year = art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or ""
                f.write(json.dumps({"pmid": pmid, "title": title, "abstract": abst, "year": year[:4]}) + "\n")
            if j % 4000 == 0:
                print("fetch", j, flush=True)
    print("ABSTRACTS DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
