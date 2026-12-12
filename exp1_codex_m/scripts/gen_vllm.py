"""Greedy tail nomination with vLLM (runs on the Colab VM).

usage: python gen_vllm.py MODEL QUERIES_JSONL OUT_JSONL [IDS_TXT]
Resumes: queries already present in OUT_JSONL are skipped.
"""
import json
import os
import sys

from vllm import LLM, SamplingParams

model, qpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
ids = set(open(sys.argv[4]).read().split()) if len(sys.argv) > 4 else None
queries = [json.loads(l) for l in open(qpath)]
if ids is not None:
    queries = [q for q in queries if q["qid"] in ids]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["qid"] for l in open(out)}
queries = [q for q in queries if q["qid"] not in done]
print(f"{model}: {len(queries)} queries to run ({len(done)} already done)", flush=True)
if not queries:
    sys.exit(0)

llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=400)
SYSTEM = "You are a knowledgeable assistant."
CHUNK = 2000
with open(out, "a") as f:
    for i in range(0, len(queries), CHUNK):
        batch = queries[i : i + CHUNK]
        convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["prompt"]}] for q in batch]
        res = llm.chat(convs, sp, use_tqdm=False)
        for q, r in zip(batch, res):
            o = r.outputs[0]
            f.write(json.dumps({"qid": q["qid"], "text": o.text, "finish": o.finish_reason,
                                "n_out": len(o.token_ids)}) + "\n")
        f.flush()
        print(f"{model}: {i + len(batch)}/{len(queries)}", flush=True)
