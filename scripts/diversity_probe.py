"""Which OpenAI model / setting gives the most diverse ideas? Small paid probe (budget capped).

Each config asks for b ideas per call (fresh context, same system prompt as the pilot). Diversity is
compared at an equal number of ideas (n_calls * b). Prices: developers.openai.com/api/docs/pricing
(standard tier, USD per 1M tokens, read 2026-11-28).
  pilot          1 call per config: token usage, accepted parameters, projected cost
  run [--names]  all calls of the chosen configs (threads), stops when the running cost reaches --cap
Outputs: data/diversity_probe/{q}_{name}.jsonl (raw text, usage, settings). Key never printed.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "diversity_probe"
SYSTEM = "Follow the requested number and format. Keep your answer concise and self-contained."
PRICE = {"gpt-5.4": (2.50, 15.0), "gpt-5.5": (5.0, 30.0), "gpt-5.6-terra": (2.0, 12.0), "gpt-6.1-terra": (1.0, 5.0),
         "gpt-6.2-sol": (2.0, 10.0), "gpt-5.4-mini": (0.75, 4.5), "gpt-6-luna": (0.10, 0.50),
         "gpt-4o": (2.50, 10.0), "gpt-4.1": (2.0, 8.0), "gpt-6.2-astra": (8.0, 40.0)}


def prompt(q, b):
    if q == "q1":
        return (f"Suggest {b} uses for an LLM. Existing uses and hypothetical possibilities are both "
                f"welcome. For each item, give a brief description and its benefit. "
                f"Output exactly {b} numbered items.")
    return ("Why might an LLM solve some reasoning problems correctly\n"
            "but fail on others that appear similarly difficult to humans?\n\n"
            f"Propose {b} scientifically plausible hypotheses. For each, briefly explain\n"
            "the mechanism and give one testable prediction. Established and\n"
            f"new explanations are both welcome. Output exactly {b} numbered hypotheses.")


# name: (q, model, effort or None, temperature or None, b, n_calls)
CONFIGS = {
    # Q1: 400 ideas per config (b = 10 -> 40 calls, b = 20 -> 20 calls). Baseline gpt-5.4 none T1 b10 reuses
    # 40 calls of the existing data/gpt54/q1_b10_r1_calls.jsonl (no new spend).
    "g54_none_T1_b20": ("q1", "gpt-5.4", "none", 1.0, 20, 20),
    "g54_none_T13_b10": ("q1", "gpt-5.4", "none", 1.3, 10, 40),
    "g54_none_T15_b10": ("q1", "gpt-5.4", "none", 1.5, 10, 40),
    "g54_none_T18_b10": ("q1", "gpt-5.4", "none", 1.8, 10, 40),
    "g54_low_b10": ("q1", "gpt-5.4", "low", None, 10, 40),
    "g54_medium_b10": ("q1", "gpt-5.4", "medium", None, 10, 40),
    "g54_high_b10": ("q1", "gpt-5.4", "high", None, 10, 40),
    "g54_xhigh_b10": ("q1", "gpt-5.4", "xhigh", None, 10, 40),
    "g55_none_T1_b10": ("q1", "gpt-5.5", "none", 1.0, 10, 40),
    "g55_high_b10": ("q1", "gpt-5.5", "high", None, 10, 40),
    "g56terra_none_T1_b10": ("q1", "gpt-5.6-terra", "none", 1.0, 10, 40),
    "g61terra_none_T1_b10": ("q1", "gpt-6.1-terra", "none", 1.0, 10, 40),
    "g61terra_none_T15_b10": ("q1", "gpt-6.1-terra", "none", 1.5, 10, 40),
    "g62sol_low_b10": ("q1", "gpt-6.2-sol", "low", None, 10, 40),
    "g62sol_high_b10": ("q1", "gpt-6.2-sol", "high", None, 10, 40),
    "g62sol_max_b10": ("q1", "gpt-6.2-sol", "max", None, 10, 40),
    "g62sol_high_b20": ("q1", "gpt-6.2-sol", "high", None, 20, 20),
    "g62astra_high_b10": ("q1", "gpt-6.2-astra", "high", None, 10, 40),
    "g54mini_none_T1_b10": ("q1", "gpt-5.4-mini", "none", 1.0, 10, 40),
    "g6luna_none_T1_b10": ("q1", "gpt-6-luna", "none", 1.0, 10, 40),
    "g4o_T1_b10": ("q1", "gpt-4o", None, 1.0, 10, 40),
    "g4o_T15_b10": ("q1", "gpt-4o", None, 1.5, 10, 40),
    "g41_T1_b10": ("q1", "gpt-4.1", None, 1.0, 10, 40),
    "g41_T15_b10": ("q1", "gpt-4.1", None, 1.5, 10, 40),
    # Q2: 200 hypotheses per config (b = 10 -> 20 calls, b = 20 -> 10 calls)
    "q2_g54_none_T1_b10": ("q2", "gpt-5.4", "none", 1.0, 10, 20),
    "q2_g54_none_T15_b10": ("q2", "gpt-5.4", "none", 1.5, 10, 20),
    "q2_g54_high_b10": ("q2", "gpt-5.4", "high", None, 10, 20),
    "q2_g54_none_T1_b20": ("q2", "gpt-5.4", "none", 1.0, 20, 10),
    "q2_g41_T15_b10": ("q2", "gpt-4.1", None, 1.5, 10, 20),
    "q2_g4o_T15_b10": ("q2", "gpt-4o", None, 1.5, 10, 20),
    "q2_g62sol_high_b20": ("q2", "gpt-6.2-sol", "high", None, 20, 10),
}


def client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    kf = Path.home() / ".config" / "idea_pilot" / "openai_key"
    if not key and kf.exists():
        key = kf.read_text().strip()
    return OpenAI(api_key=key, max_retries=4)


def request(cl, cfg, fallback=False):
    q, model, effort, temp, b, _ = cfg
    kw = {"model": model, "input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(q, b)}],
          "store": False, "max_output_tokens": 20000 if effort in ("medium", "high", "xhigh", "max") else 400 * b + 2000}
    if effort is not None and not fallback:
        kw["reasoning"] = {"effort": effort}
    if temp is not None and not (fallback and effort not in (None, "none")):
        kw["temperature"] = temp
        kw["top_p"] = 1.0
    if fallback == "notemp":
        kw.pop("temperature", None); kw.pop("top_p", None)
    r = cl.responses.create(**kw)
    u = r.usage
    return {"text": r.output_text, "status": r.status, "model_returned": r.model,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "reasoning_tokens": getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0,
            "sent": {k: kw[k] for k in ("reasoning", "temperature", "max_output_tokens") if k in kw}}


def call(cl, cfg):
    try:
        return request(cl, cfg)
    except Exception as e:                    # e.g. temperature or effort not supported by this model
        msg = str(e)[:300]
        for fb in ("notemp", True):
            try:
                out = request(cl, cfg, fallback=fb)
                out["fallback"] = f"{fb}: {msg}"
                return out
            except Exception as e2:
                msg = str(e2)[:300]
        return {"error": msg}


def cost(model, rec):
    pi, po = PRICE[model]
    return (rec.get("input_tokens", 0) * pi + rec.get("output_tokens", 0) * po) / 1e6


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["pilot", "run"])
ap.add_argument("--names", default=",".join(CONFIGS))
ap.add_argument("--cap", type=float, default=9.0, help="stop when the running cost (USD) reaches this")
ap.add_argument("--spent", type=float, default=0.0, help="cost already spent (counts toward --cap)")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
cl = client()
names = a.names.split(",")
if a.cmd == "pilot":
    tot, proj = 0.0, 0.0
    with ThreadPoolExecutor(a.threads) as ex:
        res = dict(zip(names, ex.map(lambda n: call(cl, CONFIGS[n]), names)))
    with open(OUT / "pilot.jsonl", "a") as f:
        for n in names:
            r = res[n]; cfg = CONFIGS[n]
            f.write(json.dumps({"name": n, **r}) + "\n")
            if "error" in r:
                print(f"{n:20s} ERROR {r['error'][:150]}"); continue
            c = cost(cfg[1], r); tot += c; proj += c * cfg[5]
            items = sum(1 for l in r["text"].splitlines() if l.strip()[:3].rstrip(".)").strip("*").isdigit())
            print(f"{n:20s} {r['model_returned']:24s} out={r['output_tokens']:5d} (reasoning {r['reasoning_tokens']:5d}) "
                  f"status={r['status']} numbered_lines~{items:2d} ${c:.4f}/call -> ${c * cfg[5]:.2f} for {cfg[5]} calls"
                  + (f"  FALLBACK {r['fallback'][:80]}" if "fallback" in r else ""))
    print(f"pilot spent ${tot:.3f}; projected full run ${proj:.2f}")
else:
    spent = a.spent
    lock = Lock()
    stop = False

    def job(args):
        global spent, stop
        n, k = args
        if stop:
            return
        cfg = CONFIGS[n]
        r = call(cl, cfg)
        with lock:
            spent += cost(cfg[1], r) if "error" not in r else 0
            with open(OUT / f"{cfg[0]}_{n}.jsonl", "a") as f:
                f.write(json.dumps({"name": n, "call_index": k, "q": cfg[0], "model": cfg[1], "effort": cfg[2],
                                    "temperature": cfg[3], "b": cfg[4], **r}) + "\n")
            if spent >= a.cap:
                stop = True

    todo = []
    for n in names:
        f = OUT / f"{CONFIGS[n][0]}_{n}.jsonl"
        done = {json.loads(l)["call_index"] for l in open(f)} if f.exists() else set()
        todo += [(n, k) for k in range(CONFIGS[n][5]) if k not in done]
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(job, todo))
    print(f"{len(todo)} calls in {time.time() - t0:.0f}s; running cost ${spent:.2f}" + ("  STOPPED AT CAP" if stop else ""))
