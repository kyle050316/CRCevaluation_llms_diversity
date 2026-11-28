"""Build one pooled item table per question from several models' call files.

Each requested slot becomes one item (protocol §13.3): for b=1 the whole response is the
item; for b>1 the numbered list is split, the first b recognizable items are kept, extra
items are flagged, missing slots are kept as empty (invalid) items. Model identity is kept
in the table but never shown to the judge.

Usage: prep_items.py --q q1 --out data/pooled/q1_items_src.jsonl \
          --src qwen3-4b:data/q1_r1_calls.jsonl gpt-5.4:data/gpt54/q1_b1_r1_calls.jsonl ...
"""
import argparse, json, re
from pathlib import Path

ITEM = re.compile(r"^\s*(?:\*\*)?(\d{1,2})[.)]\s+", re.M)


def split_items(text, b):
    if b == 1:
        return [text.strip()], False
    starts = [m for m in ITEM.finditer(text)]
    if not starts:
        return [text.strip()] if text.strip() else [], False
    parts = []
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else len(text)
        parts.append(text[m.start():end].strip())
    return parts[:b], len(parts) > b


ap = argparse.ArgumentParser()
ap.add_argument("--q", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--src", nargs="+", required=True, help="model:path pairs")
a = ap.parse_args()

rows = []
for spec in a.src:
    model, path = spec.split(":", 1)
    for l in open(path):
        c = json.loads(l)
        b = int(c.get("batch_size", 1))
        parts, extra = split_items(c.get("raw_text") or "", b)
        for pos in range(b):
            rows.append({"model": model, "question_id": a.q, "batch_size": b,
                         "stream": c["stream"], "call_index": c["call_index"], "item_position": pos + 1,
                         "item_text": parts[pos] if pos < len(parts) else "",
                         "missing_slot": pos >= len(parts), "extra_items_in_call": extra,
                         "truncated_call": bool(c.get("truncated"))})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
from collections import Counter
print(a.q, len(rows), "items;", dict(Counter((r["model"], r["batch_size"]) for r in rows)),
      "missing slots:", sum(r["missing_slot"] for r in rows),
      "calls with extra items:", len({(r['model'], r['batch_size'], r['stream'], r['call_index'])
                                      for r in rows if r['extra_items_in_call']}))
