"""High-probability "mode" answers of Qwen3-4B for each question (no sampling, no counts).
  gen   : row 0 = greedy answer; rows 1-8 = after the format prefix (Q1 "1. **", Q2 "**Hypothesis:**"),
          the 8 most likely next tokens, each completed greedily. Then canonicalized with the same
          prompt as the items. Writes {q}_modes.json (texts, canonical, first-token probabilities).
  embed : bge-m3 embeddings of the canonical texts -> {q}_modes_emb.npy (same space as the items).
Run gen and embed as separate steps (one GPU framework at a time).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).with_name("gen.py")).read()
exec(src[src.index("SYSTEM = "):src.index("MAX_TOKENS")], {}, ns := {})
SYSTEM, PROMPTS = ns["SYSTEM"], ns["PROMPTS"]
PREFIX = {"q1": "1. **", "q2": "**Hypothesis:**"}
MAXT = {"q1": 120, "q2": 200}

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["gen", "embed"])
ap.add_argument("--data", default="data/qwen_big")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()
D = Path(a.data)

if a.cmd == "gen":
    import mlx.core as mx
    import numpy as np
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    from semantic import CANON, LM, parse_json
    lm = LM()
    model, tok = lm.model, lm.tok
    greedy = make_sampler(temp=0.0)
    for q in a.qs.split(","):
        base = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[q]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        b_ids = tok.encode(base, add_special_tokens=False)
        p_ids = tok.encode(base + PREFIX[q], add_special_tokens=False)
        z = model(mx.array([p_ids]))[0, -1].astype(mx.float32)
        pr = np.array(mx.softmax(z, axis=-1))
        top = np.argsort(-pr)[:a.k]
        prompts = [b_ids] + [p_ids + [int(t)] for t in top]
        res = batch_generate(model, tok, prompts, max_tokens=MAXT[q], sampler=greedy, completion_batch_size=len(prompts))
        texts = [res.texts[0].strip()] + [(PREFIX[q] + tok.decode([int(t)]) + res.texts[k + 1]).strip()
                                           for k, t in enumerate(top)]
        can = lm.run([CANON[q].format(text=t) for t in texts], thinking=False, max_tokens=160)
        canon = [((parse_json(c) or {}).get("canonical") or t).strip() for t, (c, _) in zip(texts, can)]
        json.dump({"texts": texts, "canonical": canon, "first_token_prob": [None] + [float(pr[t]) for t in top]},
                  open(D / f"{q}_modes.json", "w"), indent=1)
        for c in canon:
            print(q, "|", c[:110], flush=True)
else:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-m3", device="mps")
    for q in a.qs.split(","):
        canon = json.load(open(D / f"{q}_modes.json"))["canonical"]
        E = m.encode(canon, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        np.save(D / f"{q}_modes_emb.npy", E.astype(np.float32))
        print(q, "modes emb", E.shape, flush=True)
