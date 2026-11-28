"""Mechanism-matched Z: Qwen3-4B log-prob of an item's canonical sentence, written as the start of an
answer ("1. " + canonical for Q1, "**Hypothesis:** " + canonical for Q2), under the prompt that
generated the item: its own domain (dom pool, streams D*), its own persona system prompt (per pool, P*),
or the default prompt (default and Qwen2.5-3B pools; those equal {q}_logprob_canon.jsonl and are copied).
  --marginal : for dom items instead score under all 30 domains and keep log(mean_d P(canon | d)), the
               per-call probability under the random-domain mechanism (30x the cost)
Uses only the item's own text and the call's recorded condition (no counts). One GPU job; memory capped.
Writes {q}_logprob_own.jsonl (or {q}_logprob_dommarg.jsonl): item, model, lp_sum, n_tok.
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
src = (ROOT / "gen_mech.py").read_text()
ns = {"SYSTEM": SYSTEM}
exec(src[src.index("DOMAINS = {"):src.index("if __name__")], ns)
DOMAINS, user_prompt, messages = ns["DOMAINS"], ns["user_prompt"], ns["messages"]


def canon_prefix(q, canon):
    return ("1. " if q == "q1" else "**Hypothesis:** ") + canon.strip()


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/qwen_mech")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--mem_gb", type=float, default=16.0)
ap.add_argument("--marginal", action="store_true")
ap.add_argument("--test", action="store_true", help="print a few prompts and exit (no model)")
a = ap.parse_args()
D = Path(a.data)


def default_msgs(q):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(q)}]


plan = {}
for q in a.qs.split(","):
    items = [json.loads(l) for l in open(D / f"{q}_items.jsonl")]
    cond = {}
    for m in ("dom", "per"):
        for r in map(json.loads, open(D / f"{q}_{m}_calls.jsonl")):
            cond[(r["stream"], r["call_index"])] = (m, r["condition"])
    todo = [i for i, r in enumerate(items) if r["valid"] and int(r.get("batch_size", 1)) == 1]
    groups = defaultdict(list)                      # prompt key -> item indices
    copy = []
    for i in todo:
        mc = cond.get((items[i]["stream"], items[i]["call_index"]))
        if mc is None:
            copy.append(i)
        elif a.marginal and mc[0] == "dom":
            for d in DOMAINS[q]:
                groups[("dom", d)].append(i)
        elif not a.marginal:
            groups[mc].append(i)
    plan[q] = (items, todo, groups, copy)
    print(q, len(todo), "items;", sum(map(len, groups.values())), "scorings in", len(groups), "prompts;",
          len(copy), "copied from the default-prompt canon file", flush=True)
    if a.test:
        for k in list(groups)[:3]:
            print("  ", k, json.dumps(messages(q, *k))[:300])
            print("   ->", repr(canon_prefix(q, items[groups[k][0]]["canonical"]))[:200])
if a.test:
    sys.exit()

import mlx.core as mx
from mlx_lm import load
mx.set_memory_limit(int(a.mem_gb * 2**30))
mx.set_cache_limit(int(2 * 2**30))
model, tok = load("Qwen/Qwen3-4B")
end_id = tok.convert_tokens_to_ids("<|im_end|>")

for q, (items, todo, groups, copy) in plan.items():
    t0, done = time.time(), 0
    seqs = {i: tok.encode(canon_prefix(q, items[i]["canonical"]), add_special_tokens=False) for i in todo}
    scores = defaultdict(list)                     # item -> [(lp_sum, n_tok)] (one per prompt)
    total = sum(map(len, groups.values()))
    for key, idx in groups.items():
        p_ids = tok.encode(tok.apply_chat_template(messages(q, *key), tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False), add_special_tokens=False)
        P = len(p_ids)
        same = defaultdict(list)                   # identical canonical sentences are scored once
        for i in idx:
            same[items[i]["canonical"]].append(i)
        order = sorted((v[0] for v in same.values()), key=lambda i: len(seqs[i]))
        for s in range(0, len(order), a.batch):
            chunk = order[s:s + a.batch]
            L = max(len(seqs[i]) for i in chunk)
            x = [p_ids + seqs[i] + [end_id] * (L - len(seqs[i])) for i in chunk]
            logits = model(mx.array(x)).astype(mx.float32)
            pred = logits[:, P - 1:P + L - 1, :]
            lse = mx.logsumexp(pred, axis=-1)
            tgt = mx.array([seqs[i] + [end_id] * (L - len(seqs[i])) for i in chunk])
            lp = (mx.take_along_axis(pred, tgt[..., None], axis=-1)[..., 0] - lse)
            mx.eval(lp)
            lp = lp.tolist()
            for k, i in enumerate(chunk):
                for j in same[items[i]["canonical"]]:
                    scores[j].append((float(sum(lp[k][:len(seqs[i])])), len(seqs[i])))
                    done += 1
        print(f"{q} {done}/{total} {time.time() - t0:.0f}s", flush=True)
    canon = {r["item"]: r for r in map(json.loads, open(D / f"{q}_logprob_canon.jsonl"))}
    out = D / (f"{q}_logprob_dommarg.jsonl" if a.marginal else f"{q}_logprob_own.jsonl")
    with open(out, "w") as f:
        for i in todo:
            if i in scores:
                v = np.array([s[0] for s in scores[i]])
                lp_sum = float(np.logaddexp.reduce(v) - np.log(len(v)))   # one prompt: v itself
                n_tok = scores[i][0][1]
            else:
                lp_sum, n_tok = canon[i]["lp_sum"], canon[i]["n_tok"]
            f.write(json.dumps({"item": i, "model": items[i]["model"], "lp_sum": lp_sum, "n_tok": n_tok}) + "\n")
    print(f"{q} done -> {out.name} in {time.time() - t0:.0f}s", flush=True)
