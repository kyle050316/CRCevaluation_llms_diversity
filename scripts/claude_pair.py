"""Claude Opus 5.5 ideas for the overlap comparison with gpt-6.2-sol, Q1, 20 ideas per call.
Same system and user messages as gpt_mech.py / gpt_pair.py (default mechanism).
  model  claude-opus-5-5, effort high (output_config.effort; thinking is always on for this model)
600 calls: calls 0-4 synchronously (pilot, standard price, used to project the cost), calls 5-599 through the
Message Batches API (half price). The API key is read from ANTHROPIC_API_KEY or ~/.config/idea_pilot/anthropic_key
and never printed.
Subcommands
  pilot   run calls 0..n-1 synchronously, append them to data/claude_pair/pilot_calls.jsonl, and print the
          projected batch cost of the remaining calls
  build   write data/claude_pair/batch_c55_input.jsonl (no API call)
  submit  create the batch (skipped if already submitted)
  status  poll; when the batch has ended, write data/claude_pair/q1_c55_calls.jsonl (stream C1) in the pilot
          calls format, and print the cost
  cache   reuse the canonical sentences of data/gpt_pair for identical item texts (gpt-6.2-sol's items)
The gpt-6.2-sol side is data/gpt_pair/q1_g62_calls.jsonl (stream G1). Both models' items are clustered together in
data/claude_pair (scripts/run_claude_pair.sh), so this pair has its own type mapping.
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt_mech import messages

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "claude_pair"
N, MODEL, STREAM, TAG = 600, "claude-opus-5-5", "C1", "c55"
PRICE = (4.0, 20.0)                     # USD per 1M input / output tokens, standard; the Batch API is half
MAX_TOKENS = 32000


def client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    kf = Path.home() / ".config" / "idea_pilot" / "anthropic_key"
    if not key and kf.exists():
        key = kf.read_text().strip()
    return anthropic.Anthropic(api_key=key, max_retries=4)


def params():
    msgs = messages("default", None)
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "system": msgs[0]["content"],
            "messages": [{"role": "user", "content": msgs[1]["content"]}], "output_config": {"effort": "high"}}


def record(k, msg):
    """msg: a Message as a dict."""
    text = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text").strip()
    u = msg.get("usage") or {}
    return {"stream": STREAM, "call_index": k, "batch_size": 20, "raw_text": text, "condition": None,
            "truncated": msg.get("stop_reason") != "end_turn", "stop_reason": msg.get("stop_reason"),
            "model_returned": msg.get("model"), "input_tokens": u.get("input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0)}


def pilot(n):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "pilot_calls.jsonl"
    done = {json.loads(l)["call_index"] for l in open(f)} if f.exists() else set()
    c = client()
    with open(f, "a") as fo:
        for k in range(n):
            if k in done:
                continue
            t0 = time.time()
            with c.messages.stream(**params()) as s:
                msg = s.get_final_message()
            rec = record(k, msg.model_dump())
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(f"call {k}: {rec['stop_reason']}, in {rec['input_tokens']} out {rec['output_tokens']}, "
                  f"{time.time() - t0:.0f}s, {rec['raw_text'].count(chr(10)) + 1} lines", flush=True)
    recs = [json.loads(l) for l in open(f)]
    tin = sum(r["input_tokens"] for r in recs) / len(recs)
    tout = sum(r["output_tokens"] for r in recs) / len(recs)
    spent = sum(r["input_tokens"] * PRICE[0] + r["output_tokens"] * PRICE[1] for r in recs) / 1e6
    proj = (N - len(recs)) * (tin * PRICE[0] + tout * PRICE[1]) / 2e6
    print(f"pilot: {len(recs)} calls, mean tokens in {tin:.0f} out {tout:.0f}, spent ${spent:.2f}; "
          f"projected batch cost of the other {N - len(recs)} calls ${proj:.2f}")


def first_batch_call():
    return sum(1 for _ in open(OUT / "pilot_calls.jsonl"))


def build():
    k0 = first_batch_call()
    with open(OUT / f"batch_{TAG}_input.jsonl", "w") as f:
        for k in range(k0, N):
            f.write(json.dumps({"custom_id": f"{TAG}-q1-{k:03d}", "params": params()}) + "\n")
    print(N - k0, "requests, calls", k0, "to", N - 1)


def submit():
    meta = OUT / f"batch_{TAG}_meta.json"
    if meta.exists():
        print("already submitted"); return
    reqs = [json.loads(l) for l in open(OUT / f"batch_{TAG}_input.jsonl")]
    b = client().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id, "submitted_at": time.time(), "n": len(reqs)}, open(meta, "w"), indent=1)
    print("submitted", b.id, b.processing_status)


def status():
    c = client()
    b = c.messages.batches.retrieve(json.load(open(OUT / f"batch_{TAG}_meta.json"))["batch_id"])
    print(b.processing_status, b.request_counts.model_dump())
    if b.processing_status != "ended":
        return
    recs = [json.loads(l) for l in open(OUT / "pilot_calls.jsonl")]
    spent = sum(r["input_tokens"] * PRICE[0] + r["output_tokens"] * PRICE[1] for r in recs) / 1e6
    tin = tout = bad = 0
    with open(OUT / f"batch_{TAG}_output_raw.jsonl", "w") as fr:
        for r in c.messages.batches.results(b.id):
            d = r.model_dump()
            fr.write(json.dumps(d) + "\n")
            if d["result"]["type"] != "succeeded":
                bad += 1; continue
            rec = record(int(d["custom_id"].split("-")[2]), d["result"]["message"])
            tin += rec["input_tokens"]; tout += rec["output_tokens"]
            bad += rec["truncated"]
            recs.append(rec)
    recs.sort(key=lambda x: x["call_index"])
    with open(OUT / f"q1_{TAG}_calls.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    cost = (tin * PRICE[0] + tout * PRICE[1]) / 2e6
    print(f"{len(recs)} calls written, {bad} failed or not end_turn, batch tokens in={tin} out={tout}, "
          f"batch ~${cost:.2f}, pilot ${spent:.2f}, total ~${cost + spent:.2f}")


def cache():
    items = [json.loads(l) for l in open(ROOT / "data" / "gpt_pair" / "q1_items.jsonl")]
    with open(OUT / "cache_calls.jsonl", "w") as fc, open(OUT / "cache_items.jsonl", "w") as fi:
        for it in items:
            fc.write(json.dumps({"stream": it["stream"], "call_index": it["call_index"],
                                 "raw_text": it["item_text"]}) + "\n")
            fi.write(json.dumps(it) + "\n")
    print(len(items), "cached items")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "build", "submit", "status", "cache"])
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot(a.n)
    else:
        {"build": build, "submit": submit, "status": status, "cache": cache}[a.cmd]()
