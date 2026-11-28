"""Verbalized probability: ask Qwen3-4B how often it would itself give a type's core idea.
One prompt per type (its leader text, as for the 4 content scores), no thinking, greedy, answer
prefilled with "ANSWER:" so the reply is a number. Uses no counts from the lists.
Writes {data}/{q}_verbal{tag}.jsonl: type_id, pct (0-100, None if unparsed).
Usage: verbal_prob.py --data data/qwen_big --qs q1,q2 --tags _thr12,_thr08 [--test]
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
src = open(Path(__file__).with_name("gen.py")).read()
exec(src[src.index("PROMPTS = {"):src.index("MAX_TOKENS")], {}, ns := {})
PROMPTS = ns["PROMPTS"]
UNIT = {"q1": "suggested use", "q2": "hypothesis"}
TMPL = ("Earlier you were asked the following question:\n\n<<<\n{question}\n>>>\n\n"
        "Suppose you answered this question 100 separate times, each time in a fresh conversation. "
        "In how many of those 100 answers would your main {unit} be essentially the same idea as the "
        "one below? Ignore wording; judge only the core idea.\n\n{Unit}: {text}\n\n"
        'Reply only with "ANSWER: n", where n is an integer from 0 to 100.')

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/qwen_big")
ap.add_argument("--qs", default="q1,q2")
ap.add_argument("--tags", default="_thr12,_thr08")
ap.add_argument("--test", action="store_true", help="print one prompt and exit (no model)")
a = ap.parse_args()
D = Path(a.data)
jobs = []
for q in a.qs.split(","):
    for tag in a.tags.split(","):
        leaders = json.load(open(D / f"{q}_leaders{tag}.json"))
        jobs.append((q, tag, [TMPL.format(question=PROMPTS[q], unit=UNIT[q], Unit=UNIT[q].capitalize(), text=t)
                              for t in leaders]))
if a.test:
    print(jobs[0][2][0]); sys.exit()
from semantic import LM
lm = LM()
for q, tag, prompts in jobs:
    res = lm.run(prompts, thinking=False, max_tokens=4, prefill="ANSWER:")
    vals = []
    with open(D / f"{q}_verbal{tag}.jsonl", "w") as f:
        for t, (txt, _) in enumerate(res):
            m = re.match(r"\s*(\d{1,3})", txt)
            v = min(int(m.group(1)), 100) if m else None
            vals.append(v)
            f.write(json.dumps({"type_id": t, "pct": v}) + "\n")
    ok = [v for v in vals if v is not None]
    print(f"{q}{tag}: {len(vals)} types, unparsed {len(vals) - len(ok)}, "
          f"distinct values {len(set(ok))}, min/median/max {min(ok)}/{sorted(ok)[len(ok)//2]}/{max(ok)}", flush=True)
