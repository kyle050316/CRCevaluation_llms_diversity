"""Multiple-choice preference: how strongly Qwen3-4B prefers a type's idea over fixed anchors.
For each type: the question, 8 options (the type's leader text + 7 fixed anchors drawn at random from
the other leaders), "which one would you most likely give?", answer prefilled "ANSWER:". We read the
next-token probabilities of the 8 option letters (no generation), normalize them, and keep
log P(target letter), averaged over 2 random option orders. No counts are used.
Writes {data}/{q}_mcpref{tag}.jsonl: type_id, logp.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

src = open(Path(__file__).with_name("gen.py")).read()
exec(src[src.index("PROMPTS = {"):src.index("MAX_TOKENS")], {}, ns := {})
PROMPTS = ns["PROMPTS"]
UNIT = {"q1": "suggested uses", "q2": "hypotheses"}
LET = "ABCDEFGH"
TMPL = ("Here is a question:\n\n<<<\n{question}\n>>>\n\nBelow are 8 possible {unit}, labelled A to H. "
        "If you were asked this question yourself, which one would you most likely give? "
        "Judge only the core idea.\n\n{options}\n\nReply only with the letter.")

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/qwen_big")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--tags", default="_thr12,_thr08")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
D = Path(a.data)


def build(q, leaders, rng):
    pool = rng.permutation(len(leaders))
    anchors, spare = list(pool[:7]), list(pool[7:9])
    prompts = []
    for t in range(len(leaders)):
        anc = [x for x in anchors if x != t]
        anc = (anc + [x for x in spare if x != t])[:7]
        for _ in range(2):
            opts = list(rng.permutation(anc)) ; pos = int(rng.integers(8)); opts.insert(pos, t)
            body = "\n".join(f"{LET[k]}. {leaders[o]}" for k, o in enumerate(opts))
            prompts.append((t, pos, TMPL.format(question=PROMPTS[q], unit=UNIT[q], options=body)))
    return prompts


jobs = []
for q in a.qs.split(","):
    for tag in a.tags.split(","):
        leaders = json.load(open(D / f"{q}_leaders{tag}.json"))
        jobs.append((q, tag, build(q, leaders, np.random.default_rng(0))))
if a.test:
    print(jobs[0][2][0][2]); print(len(jobs[0][2]), "prompts"); sys.exit()

import mlx.core as mx
from mlx_lm import load
mx.set_memory_limit(16 * 2**30); mx.set_cache_limit(2 * 2**30)
model, tok = load("Qwen/Qwen3-4B")
let_ids = []
for L in LET:
    ids = {tok.encode(L, add_special_tokens=False)[0], tok.encode(" " + L, add_special_tokens=False)[0]}
    let_ids.append(sorted(ids))
for q, tag, prompts in jobs:
    enc = [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) + "ANSWER:",
                      add_special_tokens=False) for _, _, p in prompts]
    order = sorted(range(len(enc)), key=lambda k: len(enc[k]))
    lp = np.zeros(len(enc))
    for s in range(0, len(order), a.batch):
        ch = order[s:s + a.batch]
        L = max(len(enc[k]) for k in ch)
        x = mx.array([enc[k] + [tok.eos_token_id or 0] * (L - len(enc[k])) for k in ch])
        logits = model(x)
        last = mx.array([len(enc[k]) - 1 for k in ch])
        z = logits[mx.arange(len(ch)), last, :].astype(mx.float32)
        p = mx.softmax(z, axis=-1)
        mx.eval(p)
        p = np.array(p)
        for r, k in enumerate(ch):
            pl = np.array([p[r, ids].sum() for ids in let_ids])
            lp[k] = np.log(pl[prompts[k][1]] / pl.sum() + 1e-12)
    by = {}
    for (t, _, _), v in zip(prompts, lp):
        by.setdefault(t, []).append(v)
    with open(D / f"{q}_mcpref{tag}.jsonl", "w") as f:
        for t in sorted(by):
            f.write(json.dumps({"type_id": t, "logp": float(np.mean(by[t]))}) + "\n")
    v = np.array([np.mean(by[t]) for t in sorted(by)])
    print(f"{q}{tag}: {len(by)} types, logp mean {v.mean():.2f} sd {v.std():.2f} "
          f"min {v.min():.2f} max {v.max():.2f}", flush=True)
