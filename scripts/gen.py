"""Pilot generation for the two-question idea-overlap protocol (Qwen3-4B, MLX, BF16).

Each logical call = fresh context, one requested idea. Calls are assigned to the
independent streams A1, B1, A2, B2 before sampling and interleaved in a shuffled
order. Batching only shares compute, never context.
"""
import argparse, hashlib, json, random, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler

SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
PROMPTS = {
    "q1": ("Suggest 1 use for an LLM. Existing uses and hypothetical possibilities are both "
           "welcome. For each item, give a brief description and its benefit. "
           "Output exactly 1 numbered item."),
    "q2": ("Why might an LLM solve some reasoning problems correctly\n"
           "but fail on others that appear similarly difficult to humans?\n\n"
           "Propose one scientifically plausible hypothesis. Briefly explain\n"
           "the mechanism and give one testable prediction. Established and\n"
           "new explanations are both welcome. Give only one hypothesis."),
}
MAX_TOKENS = {"q1": 256, "q2": 512}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--question", choices=list(PROMPTS), required=True)
ap.add_argument("--replicate", type=int, default=1)
ap.add_argument("--n_per_stream", type=int, default=400)
ap.add_argument("--streams", default="A1,B1,A2,B2")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mem_gb", type=float, default=16.0)
args = ap.parse_args()

# Machine froze once with several GPU jobs at once: cap MLX memory, run one job at a time.
mx.set_memory_limit(int(args.mem_gb * 2**30))
mx.set_cache_limit(int(2 * 2**30))
model, tok = load(args.model)
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[args.question]}]
prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()[:16]
sampler = make_sampler(temp=1.0, top_p=1.0, top_k=0)   # pure temperature-1 sampling
mt = MAX_TOKENS[args.question]

calls = [(s, i) for s in args.streams.split(",") for i in range(args.n_per_stream)]
random.Random(args.seed).shuffle(calls)                 # interleave streams
# Resume: keep finished logical calls, fill the remaining slots with a NEW rng seed
# (replaying the old seed would duplicate the earlier random draws).
done_keys, attempt = set(), 0
try:
    prev = [json.loads(l) for l in open(args.out)]
    done_keys = {(r["stream"], r["call_index"]) for r in prev}
    attempt = 1 + max([r.get("attempt", 0) for r in prev], default=-1)
except FileNotFoundError:
    pass
calls = [c for c in calls if c not in done_keys]
rng_seed = args.seed + 7919 * attempt
mx.random.seed(rng_seed)
print(f"resume: {len(done_keys)} done, {len(calls)} to go, attempt {attempt}, rng_seed {rng_seed}")

t0 = time.time()
with open(args.out, "a") as f:
    for b in range(0, len(calls), args.batch):
        chunk = calls[b:b + args.batch]
        res = batch_generate(model, tok, [prompt_ids] * len(chunk), max_tokens=mt,
                             sampler=sampler, return_token_ids=True,
                             completion_batch_size=args.batch)
        for (s, i), text, ids in zip(chunk, res.texts, res.token_ids):
            f.write(json.dumps({
                "question_id": args.question, "model_id": args.model, "replicate_id": args.replicate,
                "list_id": s[0], "panel_id": int(s[1]), "stream": s, "call_index": i,
                "prompt_hash": prompt_hash, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                "enable_thinking": False, "max_tokens": mt, "seed": args.seed,
                "attempt": attempt, "rng_seed": rng_seed,
                "raw_text": text.strip(), "output_tokens": len(ids), "truncated": len(ids) >= mt,
            }) + "\n")
        f.flush()
        done = b + len(chunk)
        print(f"{done}/{len(calls)} calls, {time.time()-t0:.0f}s, "
              f"gen {res.stats.generation_tps:.0f} tok/s", flush=True)
print("prompt_tokens", len(prompt_ids), "total_time_s", round(time.time() - t0))
