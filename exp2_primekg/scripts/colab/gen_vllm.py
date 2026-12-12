"""Greedy generation with vLLM on the Colab VM (resumable).

usage: python gen_vllm.py MODEL PROMPTS_JSONL OUT_JSONL [MAX_LEN]
"""
import json
import os
import sys

from vllm import LLM, SamplingParams

model, qpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
max_len = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
queries = [json.loads(l) for l in open(qpath)]
def _rows(path):
    good = []
    for l in open(path):
        try:
            good.append(json.loads(l))
        except json.JSONDecodeError:
            pass  # a line cut off by a copy taken mid-write
    return good


done = set()
if os.path.exists(out):
    good = _rows(out)
    with open(out, "w") as f:  # rewrite without any broken line
        for g in good:
            f.write(json.dumps(g) + "\n")
    done = {g["qid"] for g in good}
queries = [q for q in queries if q["qid"] not in done]
print(f"{model}: {len(queries)} prompts to run ({len(done)} done)", flush=True)
if queries:
    llm = LLM(model=model, max_model_len=max_len, gpu_memory_utilization=0.90, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=600)
    sysmsg = "You are a careful clinical pharmacology expert."
    nosys = any(k in model.lower() for k in ("gemma", "mistral"))
    convs = []
    for q in queries:
        if nosys:  # these chat templates have no system role
            convs.append([{"role": "user", "content": sysmsg + "\n\n" + q["prompt"]}])
        else:
            convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": q["prompt"]}])
    for s in range(0, len(queries), 200):
        res = llm.chat(convs[s:s + 200], sp, use_tqdm=False)
        with open(out, "a") as f:
            for q, r in zip(queries[s:s + 200], res):
                o = r.outputs[0]
                f.write(json.dumps({"qid": q["qid"], "drug": q["drug"], "text": o.text, "finish": o.finish_reason}) + "\n")
        print(f"{s + len(res)} / {len(queries)}", flush=True)
print("GEN DONE", flush=True)
