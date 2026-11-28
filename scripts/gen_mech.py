"""List-B mechanisms for the two-list design (Qwen3-4B, MLX). Same sampling as gen.py (temperature 1,
top_p 1, fresh context, one idea per call); only the prompt differs, drawn per call from a FIXED list:
  dom : the user prompt names one of 30 fixed domains (Q1: application area; Q2: problem area)
  per : the system prompt starts with one of 20 fixed personas
The draw is made before sampling (rng seeded by --seed) and recorded in each row ("condition").
Streams must be letter+digit (e.g. D1..D4, P1..P4) and differ from the default pool's streams.
"""
import argparse, hashlib, json, random, time

MAX_TOKENS = {"q1": 256, "q2": 512}                 # as in gen.py
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
DOMAINS = {
    "q1": ["healthcare", "education", "law", "finance", "agriculture", "manufacturing", "retail", "journalism",
           "scientific research", "software engineering", "government and public services",
           "transportation and logistics", "energy", "environmental protection", "entertainment and gaming",
           "the arts", "sports", "tourism and hospitality", "real estate", "human resources", "customer service",
           "marketing", "cybersecurity", "mental health", "accessibility for people with disabilities",
           "religion and spirituality", "family life and parenting", "personal productivity",
           "non-profit and humanitarian work", "construction and architecture"],
    "q2": ["arithmetic", "multi-digit multiplication", "algebra", "geometry", "probability", "logic-puzzle",
           "syllogism", "spatial reasoning", "temporal reasoning", "causal reasoning", "commonsense physics",
           "theory-of-mind", "planning and scheduling", "code-tracing", "counting", "analogy", "legal reasoning",
           "medical diagnosis", "science", "board-game", "string manipulation", "negation and quantifier",
           "multi-hop question-answering", "reading comprehension", "mathematical proof",
           "constraint satisfaction", "moral reasoning", "navigation", "unit conversion", "riddle"],
}
PERSONAS = ["a high-school teacher", "a hospital nurse", "a software engineer", "a small-business owner",
            "a farmer", "a lawyer", "a physics graduate student", "a retired factory worker", "a journalist",
            "a cognitive scientist", "a philosopher", "a statistician", "a novelist", "a policy maker",
            "a product manager", "a mathematician", "a linguist", "a neuroscientist", "an AI safety researcher",
            "a museum curator"]


def user_prompt(q, domain=None):
    if q == "q1":
        where = f" in {domain}" if domain else ""
        return (f"Suggest 1 use for an LLM{where}. Existing uses and hypothetical possibilities are both "
                "welcome. For each item, give a brief description and its benefit. "
                "Output exactly 1 numbered item.")
    what = f"{domain} problems" if domain else "reasoning problems"
    return (f"Why might an LLM solve some {what} correctly\n"
            "but fail on others that appear similarly difficult to humans?\n\n"
            "Propose one scientifically plausible hypothesis. Briefly explain\n"
            "the mechanism and give one testable prediction. Established and\n"
            "new explanations are both welcome. Give only one hypothesis.")


def messages(q, mech, cond):
    if mech == "dom":
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(q, cond)}]
    return [{"role": "system", "content": f"You are {cond}. " + SYSTEM}, {"role": "user", "content": user_prompt(q)}]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--question", choices=["q1", "q2"], required=True)
    ap.add_argument("--mech", choices=["dom", "per"], required=True)
    ap.add_argument("--n_per_stream", type=int, default=1000)
    ap.add_argument("--streams", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem_gb", type=float, default=16.0)
    ap.add_argument("--test", action="store_true", help="print two prompts and exit (no model)")
    args = ap.parse_args()
    pool = DOMAINS[args.question] if args.mech == "dom" else PERSONAS
    calls = [(s, i) for s in args.streams.split(",") for i in range(args.n_per_stream)]
    crng = random.Random(args.seed)
    cond = {c: pool[crng.randrange(len(pool))] for c in calls}     # fixed before any sampling
    if args.test:
        for c in calls[:2]:
            print(json.dumps(messages(args.question, args.mech, cond[c]), indent=1))
        raise SystemExit
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    mx.set_memory_limit(int(args.mem_gb * 2**30))
    mx.set_cache_limit(int(2 * 2**30))
    model, tok = load(args.model)
    sampler = make_sampler(temp=1.0, top_p=1.0, top_k=0)
    mt = MAX_TOKENS[args.question]
    random.Random(args.seed + 1).shuffle(calls)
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
    print(f"resume: {len(done_keys)} done, {len(calls)} to go, attempt {attempt}", flush=True)
    t0 = time.time()
    with open(args.out, "a") as f:
        for b in range(0, len(calls), args.batch):
            chunk = calls[b:b + args.batch]
            ids = [tok.encode(tok.apply_chat_template(messages(args.question, args.mech, cond[c]), tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False),
                              add_special_tokens=False) for c in chunk]
            res = batch_generate(model, tok, ids, max_tokens=mt, sampler=sampler, return_token_ids=True,
                                 completion_batch_size=args.batch)
            for (s, i), text, tids in zip(chunk, res.texts, res.token_ids):
                f.write(json.dumps({
                    "question_id": args.question, "model_id": args.model, "mechanism": args.mech,
                    "condition": cond[(s, i)], "list_id": s[0], "panel_id": int(s[1]), "stream": s,
                    "call_index": i, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "enable_thinking": False,
                    "max_tokens": mt, "seed": args.seed, "attempt": attempt, "rng_seed": rng_seed,
                    "raw_text": text.strip(), "output_tokens": len(tids), "truncated": len(tids) >= mt}) + "\n")
            f.flush()
            print(f"{b + len(chunk)}/{len(calls)} calls, {time.time() - t0:.0f}s", flush=True)
    print("total_time_s", round(time.time() - t0))
