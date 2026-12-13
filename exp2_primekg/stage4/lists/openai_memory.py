"""List 2, first part: a memory list from an OpenAI model. The model sees only the drug name and lists its labelled indications.

The key is read from the environment (OPENAI_API_KEY) or from a line OPENAI_API_KEY=... in exp2_primekg/.env (not in the
repository); it is never printed. Two independent samples per drug (qid drug#s0, drug#s1). Output is resumable.
The run used for stage 4 was gpt-6.2-sol with reasoning effort "low": 3,362 calls, about 3 USD.

usage: python stage4/lists/openai_memory.py --models                      list model ids that look like GPT-6.x
       python stage4/lists/openai_memory.py --model ID --pilot 50         50 random drugs, both samples; prints tokens and cost
       python stage4/lists/openai_memory.py --model ID                    all drugs
writes work/stage4/out_openai_mem.jsonl  ({"qid", "drug", "text", "usage"})
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/stage4/out_openai_mem.jsonl"
PROMPT = ("Drug: {name}\n\nList every disease or medical condition for which this drug has an approved indication according to its "
          "official label (for example the FDA or EMA label). Include the less common labelled indications and the indications of "
          "approved combination products that contain this drug. Use standard disease names, one condition per item, without dosage, "
          "line of therapy or patient-population details. If you do not know this drug, return [].\n"
          'Answer with a JSON array of strings only, for example ["hypertension", "heart failure"]. Use [] if there are none.')


def key():
    k = os.environ.get("OPENAI_API_KEY")
    f = ROOT / ".env"
    if not k and f.exists():
        for line in open(f):
            m = re.match(r"\s*OPENAI_API_KEY\s*=\s*(.+?)\s*$", line)
            if m:
                k = m.group(1).strip().strip('"').strip("'")
    if not k or "PASTE_YOUR_KEY" in k:
        raise SystemExit("No OpenAI key: put OPENAI_API_KEY=... in " + str(f))
    return k


def call(model, name, k, effort):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT.format(name=name)}]}
    if effort:
        body["reasoning_effort"] = effort
    for attempt in range(6):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": "Bearer " + k}, json=body, timeout=180)
            if r.status_code == 200:
                j = r.json()
                return j["choices"][0]["message"]["content"], j.get("usage", {})
            if r.status_code == 400 and "reasoning_effort" in r.text and "reasoning_effort" in body:
                body.pop("reasoning_effort"); continue
            if r.status_code in (429, 500, 502, 503):
                time.sleep(5 * (attempt + 1)); continue
            return None, {"error": r.status_code, "message": r.text[:300]}
        except Exception as e:
            time.sleep(3)
    return None, {"error": "retries"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true"); ap.add_argument("--model"); ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--effort", default="low"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price_in", type=float, default=2.0); ap.add_argument("--price_out", type=float, default=10.0)
    ap.add_argument("--max_usd", type=float, default=9.0, help="stop when the estimated spend of this run reaches this amount")
    a = ap.parse_args(); k = key()
    if a.models:
        r = requests.get("https://api.openai.com/v1/models", headers={"Authorization": "Bearer " + k}, timeout=60)
        print(r.status_code, sorted(m["id"] for m in r.json().get("data", []) if "gpt-6" in m["id"] or "6." in m["id"]) if r.status_code == 200 else r.text[:300])
        raise SystemExit
    tr = json.load(open(ROOT / "work/truth.json")); dm = json.load(open(ROOT / "work/drug_map.json"))
    drugs = sorted(d for d in tr["drugs"] if d in dm)
    random.Random(0).shuffle(drugs)                     # fixed random order, so a pilot is a random subset
    if a.pilot:
        drugs = drugs[: a.pilot]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(OUT)} if OUT.exists() else set()
    jobs = [(d, s) for d in drugs for s in (0, 1) if f"{d}#s{s}" not in done]
    print(len(jobs), "calls to make,", len(done), "already done", flush=True)
    tin = tout = 0; n = 0; stop = False
    with cf.ThreadPoolExecutor(a.workers) as ex, open(OUT, "a") as f:
        futs = {ex.submit(call, a.model, dm[d]["name"], k, a.effort): (d, s) for d, s in jobs}
        for fu in cf.as_completed(futs):
            d, s = futs[fu]; text, usage = fu.result()
            if text is None:
                print("failed:", d, usage, flush=True); continue
            f.write(json.dumps({"qid": f"{d}#s{s}", "drug": d, "text": text, "usage": usage}) + "\n"); f.flush()
            tin += usage.get("prompt_tokens", 0); tout += usage.get("completion_tokens", 0); n += 1
            cost = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
            if n % 100 == 0:
                print(f"{n} calls, tokens in {tin} out {tout}, about ${cost:.2f}", flush=True)
            if cost >= a.max_usd and not stop:
                stop = True; print("spend limit reached, cancelling the rest", flush=True)
                for g in futs:
                    g.cancel()
    cost = tin / 1e6 * a.price_in + tout / 1e6 * a.price_out
    print(f"finished: {n} calls, tokens in {tin} out {tout}, about ${cost:.2f} at ${a.price_in}/{a.price_out} per million; "
          f"per drug (2 samples): in {2 * tin / max(n, 1):.0f}, out {2 * tout / max(n, 1):.0f} tokens")
