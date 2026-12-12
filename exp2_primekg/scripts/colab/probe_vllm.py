"""Probe scores on the Colab VM: log P(Yes) - log P(No) for "is <disease> an approved indication of <drug>?".

usage: python probe_vllm.py MODEL PAIRS_JSONL OUT_JSONL
PAIRS_JSONL rows: {"qid", "drug_name", "disease_name"}
"""
import json
import math
import os
import sys

from vllm import LLM, SamplingParams

model, qpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(qpath)]
done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
rows = [r for r in rows if r["qid"] not in done]
print(f"{model}: {len(rows)} pairs to score", flush=True)
if rows:
    llm = LLM(model=model, max_model_len=1024, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    yes = {tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes"]}
    no = {tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no"]}
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    convs = [[{"role": "user", "content":
               f"Is {r['disease_name']} an approved indication of the drug {r['drug_name']}? Answer Yes or No."}]
             for r in rows]
    for s in range(0, len(rows), 2000):
        res = llm.chat(convs[s:s + 2000], sp, use_tqdm=False)
        with open(out, "a") as f:
            for r, o in zip(rows[s:s + 2000], res):
                lp = o.outputs[0].logprobs[0]
                py = sum(math.exp(v.logprob) for k, v in lp.items() if k in yes)
                pn = sum(math.exp(v.logprob) for k, v in lp.items() if k in no)
                f.write(json.dumps({"qid": r["qid"], "score": math.log(py + 1e-9) - math.log(pn + 1e-9)}) + "\n")
        print(f"{s + len(res)} / {len(rows)}", flush=True)
print("PROBE DONE", flush=True)
