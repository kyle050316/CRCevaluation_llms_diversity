"""Two-model overlap data, Q1, 20 ideas per call, default prompt (same messages as gpt_mech.py):
  g62  gpt-6.2-sol, reasoning effort high (as in gpt_mech.py)
  g54  gpt-5.4-2026-03-05, reasoning effort none, temperature 1 (the diversity probe's quality-safe setting)
600 calls per model, through the Batch API (half the standard price; one batch per model). Calls 0-199 of
gpt-6.2-sol already exist (data/gpt_mech/q1_default_calls.jsonl, same prompt and settings), so only calls
200-599 are requested for it. The API key is read as in gpt_mech.py and never printed.
Subcommands
  build   write data/gpt_pair/batch_{tag}_input.jsonl (no API call)
  submit  upload and create one batch per model (skips a model whose batch was already submitted)
  cache   reuse the canonical sentences of data/gpt_mech for identical item texts
  status  poll; when a batch is done, save its raw output and write data/gpt_pair/q1_{tag}_calls.jsonl in the
          pilot calls format (stream G1 = gpt-6.2-sol, K1 = gpt-5.4), and print the batch cost
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt_mech import client, messages

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gpt_pair"
N = 600
MODELS = {
    "g62": {"model": "gpt-6.2-sol", "stream": "G1", "first": 200, "price": (2.0, 10.0),
            "kw": {"reasoning": {"effort": "high"}, "max_output_tokens": 20000}},
    "g54": {"model": "gpt-5.4-2026-03-05", "stream": "K1", "first": 0, "price": (2.50, 15.0),
            "kw": {"reasoning": {"effort": "none"}, "temperature": 1.0, "max_output_tokens": 10000}},
}


def text_of(body):
    out = []
    for o in body.get("output", []) or []:
        if o.get("type") == "message":
            for c in o.get("content", []) or []:
                if c.get("type") == "output_text" and c.get("text") is not None:
                    out.append(c["text"])
    return "".join(out).strip()


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, m in MODELS.items():
        with open(OUT / f"batch_{tag}_input.jsonl", "w") as f:
            for k in range(m["first"], N):
                body = {"model": m["model"], "input": messages("default", None), "store": False, **m["kw"]}
                f.write(json.dumps({"custom_id": f"{tag}|q1|{k:03d}", "method": "POST", "url": "/v1/responses",
                                    "body": body}) + "\n")
        print(tag, N - m["first"], "requests")


def submit():
    c = client()
    for tag in MODELS:
        meta = OUT / f"batch_{tag}_meta.json"
        if meta.exists():
            print(tag, "already submitted"); continue
        f = c.files.create(file=open(OUT / f"batch_{tag}_input.jsonl", "rb"), purpose="batch")
        b = c.batches.create(input_file_id=f.id, endpoint="/v1/responses", completion_window="24h",
                             metadata={"study": "idea-overlap-pair", "model": tag})
        json.dump({"batch_id": b.id, "input_file_id": f.id, "submitted_at": time.time()}, open(meta, "w"), indent=1)
        print(tag, "submitted", b.id, b.status)


def status():
    c = client()
    total = 0.0
    for tag, m in MODELS.items():
        b = c.batches.retrieve(json.load(open(OUT / f"batch_{tag}_meta.json"))["batch_id"])
        print(tag, b.status, b.request_counts)
        if b.status != "completed":
            continue
        raw = OUT / f"batch_{tag}_output_raw.jsonl"
        raw.write_text(c.files.content(b.output_file_id).text)
        if b.error_file_id:
            (OUT / f"batch_{tag}_errors_raw.jsonl").write_text(c.files.content(b.error_file_id).text)
        recs, tin, tout, bad = [], 0, 0, 0
        if tag == "g62":                              # calls 0-199 from the earlier synchronous run
            recs = [json.loads(l) for l in open(ROOT / "data" / "gpt_mech" / "q1_default_calls.jsonl")]
        for line in open(raw):
            r = json.loads(line)
            resp = r.get("response") or {}
            d = resp.get("body") or {}
            u = d.get("usage") or {}
            tin += u.get("input_tokens", 0); tout += u.get("output_tokens", 0)
            if resp.get("status_code") != 200 or d.get("status") != "completed":
                bad += 1
            if resp.get("status_code") != 200:
                continue
            recs.append({"stream": m["stream"], "call_index": int(r["custom_id"].split("|")[2]), "batch_size": 20,
                         "raw_text": text_of(d), "condition": None, "truncated": d.get("status") != "completed",
                         "model_returned": d.get("model"), "input_tokens": u.get("input_tokens", 0),
                         "output_tokens": u.get("output_tokens", 0)})
        recs.sort(key=lambda x: x["call_index"])
        with open(OUT / f"q1_{tag}_calls.jsonl", "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        cost = (tin * m["price"][0] + tout * m["price"][1]) / 2e6
        total += cost
        print(f"  {tag}: {len(recs)} calls written, {bad} failed or incomplete, tokens in={tin} out={tout}, "
              f"batch cost ~${cost:.2f}")
    print(f"batch cost so far ~${total:.2f}")


def cache():
    """Canonicalization cache for semantic.py canon_items: reuse the canonical sentences already made for the
    gpt_mech items (same canonicalization prompt, greedy decoding), keyed by item text."""
    items = [json.loads(l) for l in open(ROOT / "data" / "gpt_mech" / "q1_items.jsonl")]
    with open(OUT / "cache_calls.jsonl", "w") as fc, open(OUT / "cache_items.jsonl", "w") as fi:
        for it in items:
            fc.write(json.dumps({"stream": it["stream"], "call_index": it["call_index"],
                                 "raw_text": it["item_text"]}) + "\n")
            fi.write(json.dumps(it) + "\n")
    print(len(items), "cached items")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "submit", "status", "cache"])
    {"build": build, "submit": submit, "status": status, "cache": cache}[ap.parse_args().cmd]()
