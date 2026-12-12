"""LLM confidence for every pool candidate (runs on the Colab VM).  No labels are used.

  qa_*   : log-probability that the model answers the tail's name to "name one value of property r for h"
           (sum / mean over answer tokens, first token, and the end-of-turn token after the name)
  j_lp_* : log-probability of "Yes" / "No" when asked whether the tail is a correct value

usage: python score_vllm.py MODEL IN_JSONL OUT_JSONL
"""
import json
import sys

from vllm import LLM, SamplingParams

model, inp, out = sys.argv[1:4]
rows = [json.loads(l) for l in open(inp)]
llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90, seed=0)
tok = llm.get_tokenizer()
SYSTEM = "You are a knowledgeable assistant."


def qa_msgs(r):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f'Entity: {r["h_label"]} ({r["h_desc"]})\nProperty: "{r["r_label"]}" '
                                        f'({r["r_desc"]})\nQuestion: name one value of the property '
                                        f'"{r["r_label"]}" for {r["h_label"]}. Answer with the entity name only.'}]


def judge_msgs(r):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f'Entity: {r["h_label"]} ({r["h_desc"]})\nProperty: "{r["r_label"]}" '
                                        f'({r["r_desc"]})\nCandidate value: {r["t_label"]} ({r["t_desc"]})\n'
                                        f'Is "{r["t_label"]}" a correct value of the property "{r["r_label"]}" '
                                        f'for {r["h_label"]}? Answer Yes or No.'}]


# end-of-turn marker that the chat template puts right after an assistant message
probe = tok.apply_chat_template(qa_msgs(rows[0]) + [{"role": "assistant", "content": "XQZ"}], tokenize=False)
end_ids = tok.encode(probe.split("XQZ", 1)[1], add_special_tokens=False)
END = end_ids[0]
print("end-of-turn token:", repr(tok.decode([END])), flush=True)

prompts, spans = [], []
for r in rows:
    pre = tok.encode(tok.apply_chat_template(qa_msgs(r), add_generation_prompt=True, tokenize=False),
                     add_special_tokens=False)
    ans = tok.encode(r["t_label"], add_special_tokens=False)
    prompts.append({"prompt_token_ids": list(pre) + ans + [END]})
    spans.append((len(pre), len(ans)))
res = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
qa = []
for p, (a, n), o in zip(prompts, spans, res):
    ids = p["prompt_token_ids"]
    lps = [o.prompt_logprobs[j][ids[j]].logprob for j in range(a, a + n + 1)]
    qa.append(dict(qa_sum=sum(lps[:-1]), qa_mean=sum(lps[:-1]) / max(n, 1), qa_first=lps[0], qa_end=lps[-1], qa_ntok=n))
print("qa done", flush=True)

jp = [tok.apply_chat_template(judge_msgs(r), add_generation_prompt=True, tokenize=False) for r in rows]
res = llm.generate(jp, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
with open(out, "w") as f:
    for r, q, o in zip(rows, qa, res):
        top = o.outputs[0].logprobs[0]
        yes = max([v.logprob for v in top.values() if (v.decoded_token or "").strip().lower() == "yes"], default=-30.0)
        no = max([v.logprob for v in top.values() if (v.decoded_token or "").strip().lower() == "no"], default=-30.0)
        f.write(json.dumps({"i": r["i"], **q, "j_lp_yes": yes, "j_lp_no": no}) + "\n")
print("SCORE DONE", model, flush=True)
