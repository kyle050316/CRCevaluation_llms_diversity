"""Check the prefilled no-thinking judge on a few real items: education items (should match)
and non-education items whose nearest candidates are all education (should answer 0)."""
import json, re, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from semantic import LM, JUDGE_TMPL, JUDGE_RULE, UNIT, DATA

q = "q1"
items = [json.loads(l) for l in open(DATA / f"{q}_items.jsonl")]
E = np.load(DATA / f"{q}_emb.npy")
edu = re.compile(r"student|learn|educat|tutor|study|teach|school|academ|lesson|course", re.I)
pool = [i for i in range(400) if edu.search(items[i]["canonical"])][:150]
non = [i for i in range(len(items)) if not edu.search(items[i]["canonical"])][:5]
ed = [600, 900, 1200, 1300, 1500]
prompts, meta = [], []
for i in ed + non:
    sims = E[pool] @ E[i]
    order = np.argsort(-sims)[:10]
    cands = [items[pool[o]]["canonical"] for o in order]
    prompts.append(JUDGE_TMPL.format(rule=JUDGE_RULE[q], new=items[i]["canonical"],
                                     cands="\n".join(f"{n+1}. {c}" for n, c in enumerate(cands)), unit=UNIT[q]))
    meta.append((i, "edu" if i in ed else "NON-edu", cands, float(sims[order[0]])))
lm = LM()
for (i, kind, cands, s), (txt, _) in zip(meta, lm.run(prompts, thinking=False, max_tokens=3, prefill="ANSWER:")):
    m = re.match(r"\s*(\d+)", txt)
    k = int(m.group(1)) if m else None
    print(f"[{kind}] top_sim={s:.3f} answer={txt!r}\n   NEW : {items[i]['canonical']}\n   PICK: {cands[k-1] if k else '(none)'}")
