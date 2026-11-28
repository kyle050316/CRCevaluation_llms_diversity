"""gpt-6.2-sol (effort high), Q1, 20 ideas per call: default pool vs one list-B mechanism pool.
Same prompt as the diversity probe; the mechanism (random domain or persona, from the same fixed lists as
gen_mech.py) is drawn per call before any request and recorded. Resumable; stops when the running cost
reaches --cap (USD, standard prices, developers.openai.com/api/docs/pricing). Key never printed.
Usage: gpt_mech.py run --mechs default,dom --n 200 --cap 5
Outputs: data/gpt_mech/q1_{mech}.jsonl
"""
import argparse, json, os, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "gpt_mech"
MODEL, EFFORT, B = "gpt-6.2-sol", "high", 20
PRICE = (2.0, 10.0)                                    # USD per 1M input / output tokens
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
src = (ROOT / "scripts" / "gen_mech.py").read_text()
ns = {}
exec(src[src.index("DOMAINS = {"):src.index("def user_prompt")], ns)
DOMAINS, PERSONAS = ns["DOMAINS"]["q1"], ns["PERSONAS"]


def messages(mech, cond):
    where = f" in {cond}" if mech == "dom" else ""
    user = (f"Suggest {B} uses for an LLM{where}. Existing uses and hypothetical possibilities are both "
            f"welcome. For each item, give a brief description and its benefit. Output exactly {B} numbered items.")
    system = (f"You are {cond}. " + SYSTEM) if mech == "per" else SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    kf = Path.home() / ".config" / "idea_pilot" / "openai_key"
    if not key and kf.exists():
        key = kf.read_text().strip()
    return OpenAI(api_key=key, max_retries=4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["show", "run"])
    ap.add_argument("--mechs", default="default,dom")
    ap.add_argument("--n", type=int, default=200, help="calls per mechanism")
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {}
    for m in a.mechs.split(","):
        rng = random.Random({"default": 61, "dom": 62, "per": 63}[m])
        pool = DOMAINS if m == "dom" else PERSONAS if m == "per" else [None]
        conds[m] = [pool[rng.randrange(len(pool))] for _ in range(a.n)]
    if a.cmd == "show":
        for m in conds:
            print(m, json.dumps(messages(m, conds[m][0]))[:400])
        raise SystemExit
    cl, lock, state = client(), Lock(), {"spent": 0.0, "stop": False}
    for m in conds:                                     # cost already spent in earlier runs counts too
        f = OUT / f"q1_{m}.jsonl"
        if f.exists():
            for r in map(json.loads, open(f)):
                state["spent"] += (r.get("input_tokens", 0) * PRICE[0] + r.get("output_tokens", 0) * PRICE[1]) / 1e6

    def job(args):
        m, k = args
        if state["stop"]:
            return
        kw = {"model": MODEL, "input": messages(m, conds[m][k]), "reasoning": {"effort": EFFORT},
              "max_output_tokens": 20000, "store": False}
        try:
            r = cl.responses.create(**kw)
            u = r.usage
            rec = {"mechanism": m, "condition": conds[m][k], "call_index": k, "model_returned": r.model,
                   "status": r.status, "raw_text": r.output_text, "input_tokens": u.input_tokens,
                   "output_tokens": u.output_tokens,
                   "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0}
        except Exception as e:
            rec = {"mechanism": m, "condition": conds[m][k], "call_index": k, "error": str(e)[:300]}
        with lock:
            state["spent"] += (rec.get("input_tokens", 0) * PRICE[0] + rec.get("output_tokens", 0) * PRICE[1]) / 1e6
            with open(OUT / f"q1_{m}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if state["spent"] >= a.cap:
                state["stop"] = True

    todo = []
    for m in conds:                                     # interleave mechanisms so a cap stop stays balanced
        f = OUT / f"q1_{m}.jsonl"
        done = {r["call_index"] for r in map(json.loads, open(f)) if "error" not in r} if f.exists() else set()
        todo.append([(m, k) for k in range(a.n) if k not in done])
    order = [x for grp in zip(*todo) for x in grp] + [x for grp in todo for x in grp[min(map(len, todo)):]]
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(job, order))
    print(f"{len(order)} calls in {time.time() - t0:.0f}s; running cost ${state['spent']:.2f}"
          + ("  STOPPED AT CAP" if state["stop"] else ""))
