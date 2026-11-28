"""GPT-5.4 generation for the idea-overlap protocol, one replicate (r=1).

Conditions (each call = fresh context; streams A1/B1/A2/B2 pre-assigned):
  Q1 b=1   4 x 400 = 1,600 calls   max_output_tokens 256
  Q2 b=1   4 x 400 = 1,600 calls   max_output_tokens 512
  Q1 b=5   4 x  80 =   320 calls   max_output_tokens 1280
  Q1 b=10  4 x  40 =   160 calls   max_output_tokens 2560
Settings: gpt-5.4-2026-03-05, reasoning effort none, temperature 1.0, top_p 1.0
(temperature/top_p are only accepted with effort none), store=False, no tools/history.

Subcommands:
  build   write data/gpt54/batch_input.jsonl (no API call)
  test    N synchronous calls per condition on a separate "T" stream (pilot, not main data)
  submit  upload batch_input.jsonl and create one Batch (refuses if one was already submitted)
  status  poll the Batch; when done, save raw output/error files and parse per-condition calls
The API key is read from ~/.config/idea_pilot/openai_key (or OPENAI_API_KEY) and never printed.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gpt54"
MODEL = "gpt-5.4-2026-03-05"
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
Q2 = ("Why might an LLM solve some reasoning problems correctly\n"
      "but fail on others that appear similarly difficult to humans?\n\n"
      "Propose one scientifically plausible hypothesis. Briefly explain\n"
      "the mechanism and give one testable prediction. Established and\n"
      "new explanations are both welcome. Give only one hypothesis.")
# (question, batch size b, calls per stream, max_output_tokens)
CONDS = [("q1", 1, 400, 256), ("q2", 1, 400, 512), ("q1", 5, 80, 1280), ("q1", 10, 40, 2560)]
STREAMS = ["A1", "B1", "A2", "B2"]
PRICE_IN, PRICE_OUT = 2.50, 15.00          # USD per 1M tokens, standard; Batch is 50% off


def user_prompt(q, b):
    if q == "q2":
        return Q2
    if b == 1:
        return ("Suggest 1 use for an LLM. Existing uses and hypothetical possibilities are both "
                "welcome. For each item, give a brief description and its benefit. "
                "Output exactly 1 numbered item.")
    return (f"Suggest {b} uses for an LLM. Existing uses and hypothetical possibilities are both "
            f"welcome. For each item, give a brief description and its benefit. "
            f"Output exactly {b} numbered items.")


def body(q, b, mt):
    return {"model": MODEL,
            "input": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user_prompt(q, b)}],
            "reasoning": {"effort": "none"}, "temperature": 1.0, "top_p": 1.0,
            "max_output_tokens": mt, "store": False}


def client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    kf = Path.home() / ".config" / "idea_pilot" / "openai_key"
    if not key and kf.exists():
        key = kf.read_text().strip()
    if not key:
        sys.exit("No API key: create ~/.config/idea_pilot/openai_key (see instructions).")
    return OpenAI(api_key=key, max_retries=5)


def text_of(resp_body):
    out = []
    for o in resp_body.get("output", []) or []:
        if o.get("type") == "message":
            for c in o.get("content", []) or []:
                if c.get("type") == "output_text" and c.get("text") is not None:
                    out.append(c["text"])
    return "".join(out).strip()


def cmd_build(a):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for q, b, n, mt in CONDS:
        for s in STREAMS:
            for i in range(n):
                cid = f"gpt54|{q}|b{b}|r1|{s}|{i:03d}"
                lines.append({"custom_id": cid, "method": "POST", "url": "/v1/responses",
                              "body": body(q, b, mt)})
    random.Random(20261127).shuffle(lines)      # interleave conditions and streams
    p = OUT / "batch_input.jsonl"
    with open(p, "w") as f:
        for l in lines:
            f.write(json.dumps(l) + "\n")
    by = {}
    for l in lines:
        k = "|".join(l["custom_id"].split("|")[1:3])
        by[k] = by.get(k, 0) + 1
    print(f"wrote {p} with {len(lines)} requests: {by}, size {p.stat().st_size/1e6:.2f} MB")


def cmd_test(a):
    OUT.mkdir(parents=True, exist_ok=True)
    c = client()
    p = OUT / "test_calls.jsonl"
    tin = tout = 0
    with open(p, "a") as f:
        for q, b, n, mt in CONDS:
            for i in range(a.n):
                t0 = time.time()
                r = c.responses.create(**body(q, b, mt))
                d = r.model_dump()
                u = d.get("usage") or {}
                tin += u.get("input_tokens", 0); tout += u.get("output_tokens", 0)
                rec = {"pilot": True, "question_id": q, "batch_size": b, "stream": "T", "call_index": i,
                       "response_id": d.get("id"), "model_returned": d.get("model"), "status": d.get("status"),
                       "incomplete_details": d.get("incomplete_details"), "usage": u,
                       "temperature": d.get("temperature"), "top_p": d.get("top_p"),
                       "reasoning": d.get("reasoning"), "latency_s": round(time.time() - t0, 2),
                       "raw_text": text_of(d)}
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"{q} b={b} #{i}: status={rec['status']} out_tok={u.get('output_tokens')} "
                      f"| {rec['raw_text'][:90]!r}")
    print(f"test tokens in={tin} out={tout}, cost ~${tin*PRICE_IN/1e6 + tout*PRICE_OUT/1e6:.3f} (standard)")


def cmd_submit(a):
    meta = OUT / "batch_meta.json"
    if meta.exists() and not a.force:
        sys.exit(f"A batch was already submitted ({meta}); use status, or --force to submit again.")
    c = client()
    f = c.files.create(file=open(OUT / "batch_input.jsonl", "rb"), purpose="batch")
    b = c.batches.create(input_file_id=f.id, endpoint="/v1/responses", completion_window="24h",
                         metadata={"protocol": "idea-overlap-2.0", "replicate": "r1"})
    json.dump({"batch_id": b.id, "input_file_id": f.id, "submitted_at": time.time(),
               "model": MODEL}, open(meta, "w"), indent=1)
    print("submitted batch", b.id, "status", b.status)


def cmd_status(a):
    meta = json.load(open(OUT / "batch_meta.json"))
    c = client()
    b = c.batches.retrieve(meta["batch_id"])
    print("status", b.status, "counts", b.request_counts)
    if b.status != "completed":
        return
    raw = OUT / "batch_output_raw.jsonl"
    raw.write_text(c.files.content(b.output_file_id).text)
    if b.error_file_id:
        (OUT / "batch_errors_raw.jsonl").write_text(c.files.content(b.error_file_id).text)
    files, tin, tout, failed = {}, 0, 0, []
    for line in open(raw):
        r = json.loads(line)
        _, q, bb, rep, s, i = r["custom_id"].split("|")
        resp = r.get("response") or {}
        d = resp.get("body") or {}
        u = d.get("usage") or {}
        tin += u.get("input_tokens", 0); tout += u.get("output_tokens", 0)
        if resp.get("status_code") != 200:
            failed.append(r["custom_id"])
        rec = {"question_id": q, "batch_size": int(bb[1:]), "replicate_id": 1, "model_id": MODEL,
               "list_id": s[0], "panel_id": int(s[1]), "stream": s, "call_index": int(i),
               "custom_id": r["custom_id"], "request_id": resp.get("request_id"),
               "status_code": resp.get("status_code"), "response_id": d.get("id"),
               "model_returned": d.get("model"), "status": d.get("status"),
               "incomplete_details": d.get("incomplete_details"),
               "truncated": (d.get("incomplete_details") or {}).get("reason") == "max_output_tokens",
               "created_at": d.get("created_at"), "usage": u, "temperature": d.get("temperature"),
               "top_p": d.get("top_p"), "reasoning": d.get("reasoning"),
               "raw_text": text_of(d), "error": r.get("error")}
        files.setdefault(f"{q}_b{bb[1:]}_r1_calls.jsonl", []).append(rec)
    for name, recs in files.items():
        recs.sort(key=lambda x: (x["stream"], x["call_index"]))
        with open(OUT / name, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        print(name, len(recs))
    print(f"tokens in={tin} out={tout}; batch cost ~${(tin*PRICE_IN + tout*PRICE_OUT)/2e6:.2f}; "
          f"failed {len(failed)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test", "submit", "status"])
    ap.add_argument("--n", type=int, default=3, help="test calls per condition")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"build": cmd_build, "test": cmd_test, "submit": cmd_submit, "status": cmd_status}[a.cmd](a)
