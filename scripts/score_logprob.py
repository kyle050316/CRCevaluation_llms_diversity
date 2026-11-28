"""Score each b=1 item with Qwen3-4B: log p(item text | the generation prompt), teacher forced.
For Qwen items this is the generator's own probability of its output; for GPT items it is a proxy
(Qwen's view of how typical the text is). One GPU job; memory capped.
Writes data/pooled/{q}_logprob.jsonl: item index, model, lp_sum, n_tok.
--mode title scores only the idea-defining prefix (Q1: "1. **Title**"; Q2: the hypothesis
sentence) and writes {q}_logprob_title.jsonl.
"""
import argparse, json, re, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load

sys.argv, _argv = sys.argv[:1], sys.argv           # gen.py parses argv at import; keep only constants
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
src = open(Path(__file__).with_name("gen.py")).read()
PROMPTS = {}
exec(src[src.index("PROMPTS = {"):src.index("MAX_TOKENS")], {}, ns := {})
PROMPTS = ns["PROMPTS"]
sys.argv = _argv

OUTNAME = {"full": "{q}_logprob.jsonl", "title": "{q}_logprob_title.jsonl", "canon": "{q}_logprob_canon.jsonl"}


def canon_prefix(q, canon):
    return ("1. " if q == "q1" else "**Hypothesis:** ") + canon.strip()


def title_prefix(q, text):
    t = text.strip()
    if q == "q1":
        m = re.match(r"\s*(?:\d+[.)]\s*)?\*\*(.+?)\*\*", t)
        if m:
            return t[:m.end()]
        m = re.match(r"[^:\n]{3,120}:", t)
        return m.group(0) if m else " ".join(t.split()[:12])
    m = re.search(r"hypothesis[^:\n]*:\**\s*", t, re.I)
    start = m.end() if m else 0
    e = re.search(r"\.(?=\s|\*|$)|\n", t[start:])
    end = start + (e.end() if e else min(len(t) - start, 300))
    return t[:end]


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pooled")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--mem_gb", type=float, default=16.0)
ap.add_argument("--mode", choices=["full", "title", "canon"], default="full",
                help="canon: the canonical sentence as the start of an answer (style-normalized core idea)")
ap.add_argument("--reuse", default=None, help="data dir whose {q}_items + logprob file (same mode) are reused by text")
ap.add_argument("--test", action="store_true", help="print a few prefixes and exit (no model)")
a = ap.parse_args()
if a.test:
    for q in a.qs.split(","):
        its = [json.loads(l) for l in open(Path(a.data) / f"{q}_items.jsonl")]
        for r in [x for x in its if x["valid"] and int(x.get("batch_size", 1)) == 1][::397][:8]:
            print(q, r["model"], "|", repr(title_prefix(q, r["item_text"])))
    sys.exit()
mx.set_memory_limit(int(a.mem_gb * 2**30))
mx.set_cache_limit(int(2 * 2**30))
model, tok = load("Qwen/Qwen3-4B")
end_id = tok.convert_tokens_to_ids("<|im_end|>")

for q in a.qs.split(","):
    D = Path(a.data)
    items = [json.loads(l) for l in open(D / f"{q}_items.jsonl")]
    todo = [i for i, r in enumerate(items) if r["valid"] and int(r.get("batch_size", 1)) == 1]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[q]}]
    p_ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False), add_special_tokens=False)
    if a.mode == "title":   # prefix only: no end token, the response continues after it
        seqs = {i: tok.encode(title_prefix(q, items[i]["item_text"]), add_special_tokens=False) for i in todo}
    elif a.mode == "canon":  # canonical sentence written as the start of an answer, no end token
        seqs = {i: tok.encode(canon_prefix(q, items[i]["canonical"]), add_special_tokens=False) for i in todo}
    else:
        seqs = {i: tok.encode(items[i]["item_text"].strip(), add_special_tokens=False) + [end_id] for i in todo}
    out, t0 = {}, time.time()
    key = (lambda r: r["canonical"]) if a.mode == "canon" else (lambda r: r["item_text"])
    if a.reuse:
        R = Path(a.reuse); old = [json.loads(l) for l in open(R / f"{q}_items.jsonl")]
        known = {key(old[r["item"]]): (r["lp_sum"], r["n_tok"]) for r in map(json.loads, open(R / OUTNAME[a.mode].format(q=q)))}
        for i in todo:
            if key(items[i]) in known:
                out[i] = known[key(items[i])]
        print(f"{q}: reused {len(out)} of {len(todo)} items from {R}", flush=True)
    order = sorted([i for i in todo if i not in out], key=lambda i: len(seqs[i]))
    for s in range(0, len(order), a.batch):
        chunk = order[s:s + a.batch]
        L = max(len(seqs[i]) for i in chunk)
        P = len(p_ids)
        x = [p_ids + seqs[i] + [end_id] * (L - len(seqs[i])) for i in chunk]
        logits = model(mx.array(x)).astype(mx.float32)          # [b, P+L, V]
        pred = logits[:, P - 1:P + L - 1, :]                      # positions predicting response tokens
        lse = mx.logsumexp(pred, axis=-1)
        tgt = mx.array([seqs[i] + [end_id] * (L - len(seqs[i])) for i in chunk])
        lp = mx.take_along_axis(pred, tgt[..., None], axis=-1)[..., 0] - lse
        mx.eval(lp)
        lp = lp.tolist()
        for k, i in enumerate(chunk):
            n = len(seqs[i])
            out[i] = (float(sum(lp[k][:n])), n)
        if s // a.batch % 50 == 0:
            print(f"{q} {s + len(chunk)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    with open(D / OUTNAME[a.mode].format(q=q), "w") as f:
        for i in todo:
            f.write(json.dumps({"item": i, "model": items[i]["model"], "lp_sum": out[i][0],
                                "n_tok": out[i][1]}) + "\n")
    print(f"{q} done: {len(todo)} items in {time.time() - t0:.0f}s", flush=True)
