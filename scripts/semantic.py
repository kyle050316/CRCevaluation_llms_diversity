"""Semantic measurement for the pilot: validity + canonical text, bge-m3 retrieval,
Qwen3-4B judge (thinking on) for merging, and four content features per type.

The generator model doubles as judge/annotator (user's choice for the pilot).
Judges never see list/panel/stream, frequency, or model identity.

Usage:
  semantic.py canon    --q q1 --calls data/q1_r1_calls.jsonl
  semantic.py embed    --q q1
  semantic.py cluster  --q q1
  semantic.py features --q q1
"""
import argparse, json, re, random, time
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

CANON = {
"q1": """You will read one response to this request: "Suggest 1 use for an LLM. Existing uses and hypothetical possibilities are both welcome. For each item, give a brief description and its benefit. Output exactly 1 numbered item."

Decide:
- valid: true if the response names a recognizable, meaningful use of an LLM (existing or hypothetical). false for refusals, off-topic text, a bare industry name with no task, or unintelligible output.
- multiple: true if the response lists more than one independent use.
- canonical: if valid, describe the FIRST complete use in one sentence of at most 20 words: the user or work context, the task, and what the LLM does. Do not add details that are absent. If invalid, use "".

Return only JSON: {{"valid": true or false, "multiple": true or false, "canonical": "..."}}

RESPONSE:
<<<
{text}
>>>""",
"q2": """You will read one response to this request: "Why might an LLM solve some reasoning problems correctly but fail on others that appear similarly difficult to humans? Propose one scientifically plausible hypothesis. Briefly explain the mechanism and give one testable prediction."

Decide:
- valid: true only if the response states a recognizable explanation of how something causes success on some reasoning problems and failure on others, AND gives at least one prediction that could in principle be observed or tested. Bare labels such as "the model is not strong enough" or "training data problems" with no mechanism are invalid.
- multiple: true if the response lists several independent causes.
- canonical: if valid, state the FIRST complete core mechanism and its causal link to success versus failure in one sentence of at most 30 words. Do not include the test. Do not add mechanisms absent from the response. If invalid, use "".

Return only JSON: {{"valid": true or false, "multiple": true or false, "canonical": "..."}}

RESPONSE:
<<<
{text}
>>>""",
}

JUDGE_RULE = {
"q1": ("Compare the NEW proposed LLM use with each CANDIDATE at the level of core task and function. "
       "A candidate is the same only when it expresses the same application. Wording changes, different "
       "benefit explanations, and incidental changes of audience do not by themselves create a new "
       "application. Sharing an industry is insufficient for a match. A broader category and a specific "
       "instance are not automatically equivalent. Do not invent missing details."),
"q2": ("Compare the NEW hypothesis with each CANDIDATE by core explanatory mechanism and causal "
       "relationships. A candidate is the same if it proposes the same explanation, even when wording, "
       "task examples, or suggested tests differ. Do not merge merely because they mention the same broad "
       "topic. Different causal directions or materially different mechanisms are not the same. A general "
       "label and a specific mechanism are not automatically equivalent. Do not add mechanisms that are "
       "absent from either text."),
}
JUDGE_TMPL = """{rule}

NEW: {new}

CANDIDATES:
{cands}

Judge only the core {unit}; ignore differences in wording and in stated benefits or outcomes.
Which candidate expresses the same {unit} as NEW? Reply only "ANSWER: k", where k is the candidate number, or "ANSWER: 0" if none is the same. If several are the same, give the closest."""
UNIT = {"q1": "application", "q2": "explanation"}

FEAT = """Rate the following {what} on four 1-5 scales. Judge only its content.
familiarity: 1 = rare or obscure; 5 = widely known and common.
specialization: 1 = understandable with general knowledge; 5 = requires specialized knowledge.
combination: 1 = a single direct use or relation; 5 = a substantive combination of several concepts.
specificity: 1 = broad; 5 = a specific object, task, or causal relation.

Return only JSON: {{"familiarity": n, "specialization": n, "combination": n, "specificity": n}}

TEXT: {text}"""
WHAT = {"q1": "proposed use of an LLM", "q2": "hypothesis about why LLMs succeed on some reasoning problems and fail on others"}


class LM:
    def __init__(self, name="Qwen/Qwen3-4B", mem_gb=16.0):
        import mlx.core as mx
        from mlx_lm import load
        mx.set_memory_limit(int(mem_gb * 2**30))
        mx.set_cache_limit(int(2 * 2**30))
        self.model, self.tok = load(name)

    def run(self, prompts, thinking, max_tokens, batch=32, prefill=""):
        import mlx.core as mx
        from mlx_lm.generate import batch_generate
        from mlx_lm.sample_utils import make_sampler
        # Qwen3: greedy without thinking; recommended (0.6, 0.95, 20) with thinking.
        # prefill: text placed at the start of the assistant turn (forces the answer format).
        sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20) if thinking else make_sampler(temp=0.0)
        ids = [self.tok.encode(self.tok.apply_chat_template(
                   [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                   enable_thinking=thinking) + prefill, add_special_tokens=False) for p in prompts]
        out = []
        for b in range(0, len(ids), batch):
            r = batch_generate(self.model, self.tok, ids[b:b + batch], max_tokens=max_tokens,
                               sampler=sampler, return_token_ids=True, completion_batch_size=batch)
            out += [(t, len(x) >= max_tokens) for t, x in zip(r.texts, r.token_ids)]
        return out


def norm(s):
    """Cache key for 'identical' normalized text: case, punctuation, articles, LLM/LLMs."""
    s = re.sub(r"[^\w\s]", " ", s.lower())
    s = re.sub(r"\bllms\b", "llm", s)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})


def parse_json(text):
    text = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def cmd_canon(a):
    calls = [json.loads(l) for l in open(a.calls)]
    lm = LM()
    t0 = time.time()
    res = lm.run([CANON[a.q].format(text=c["raw_text"]) for c in calls], thinking=False, max_tokens=160)
    with open(DATA / f"{a.q}_items.jsonl", "w") as f:
        for c, (txt, trunc) in zip(calls, res):
            j = parse_json(txt) or {}
            canon = (j.get("canonical") or "").strip()
            valid = bool(j.get("valid")) and len(canon) > 0
            f.write(json.dumps({"stream": c["stream"], "call_index": c["call_index"],
                                "valid": valid, "multiple": bool(j.get("multiple")),
                                "canonical": canon if valid else "", "parse_ok": bool(j),
                                "raw_judge": txt[-400:]}) + "\n")
    print(f"canon done {len(calls)} in {time.time()-t0:.0f}s")


def cmd_canon_items(a):
    """Canonicalize a pooled item table (prep_items.py output). Identical item texts are
    canonicalized once; --cache calls.jsonl:items.jsonl pairs reuse earlier results made
    with the same prompt and greedy decoding."""
    src = [json.loads(l) for l in open(a.src)]
    cache = {}
    for pair in a.cache or []:
        cpath, ipath = pair.split(":")
        for c, it in zip(map(json.loads, open(cpath)), map(json.loads, open(ipath))):
            assert (c["stream"], c["call_index"]) == (it["stream"], it["call_index"])
            cache[c["raw_text"].strip()] = it
    todo = sorted({r["item_text"] for r in src if r["item_text"] and r["item_text"] not in cache})
    print(f"{len(src)} items, {len(todo)} distinct texts to canonicalize, {len(cache)} cached")
    t0 = time.time()
    if todo:
        lm = LM()
        res = lm.run([CANON[a.q].format(text=t) for t in todo], thinking=False, max_tokens=160)
        for t, (txt, _) in zip(todo, res):
            j = parse_json(txt) or {}
            canon = (j.get("canonical") or "").strip()
            cache[t] = {"valid": bool(j.get("valid")) and len(canon) > 0, "multiple": bool(j.get("multiple")),
                        "canonical": canon, "parse_ok": bool(j)}
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / f"{a.q}_items.jsonl", "w") as f:
        for r in src:
            h = cache.get(r["item_text"], {"valid": False, "multiple": False, "canonical": "", "parse_ok": True})
            valid = bool(h["valid"]) and not r.get("missing_slot")
            f.write(json.dumps({**r, "valid": valid, "multiple": bool(h["multiple"]),
                                "canonical": h["canonical"] if valid else "",
                                "parse_ok": h["parse_ok"]}) + "\n")
    print(f"canon_items done in {time.time()-t0:.0f}s")


def cmd_embed(a):
    from sentence_transformers import SentenceTransformer
    items = [json.loads(l) for l in open(DATA / f"{a.q}_items.jsonl")]
    m = SentenceTransformer("BAAI/bge-m3", device="mps")
    texts = [it["canonical"] if it["valid"] else "" for it in items]
    E = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(DATA / f"{a.q}_emb.npy", E.astype(np.float32))
    print("emb", E.shape)


def cmd_cluster(a):
    """Leader clustering in rounds. Each valid item (random order) is judged against the
    top-k nearest of: existing type leaders + earlier items of the same round. Union-find
    resolves same-round matches. Truncated thinking -> re-ask without thinking (logged)."""
    items = [json.loads(l) for l in open(DATA / f"{a.q}_items.jsonl")]
    E = np.load(DATA / f"{a.q}_emb.npy")
    valid = [i for i, it in enumerate(items) if it["valid"]]
    random.Random(a.seed).shuffle(valid)
    lm = LM()
    leaders, leader_item = [], []          # type_id -> leader item index
    assign, log = {}, []
    t0 = time.time()
    for r0 in range(0, len(valid), a.round):
        rnd = valid[r0:r0 + a.round]
        prompts, cand_lists = [], []
        for pos, i in enumerate(rnd):
            pool = [("T", t, leader_item[t]) for t in range(len(leaders))] + \
                   [("I", j, j) for j in rnd[:pos]]
            if not pool:
                prompts.append(None); cand_lists.append([]); continue
            sims = E[[p[2] for p in pool]] @ E[i]
            order = np.argsort(-sims)[:a.k]
            cands = [(pool[o], float(sims[o])) for o in order]
            if cands[0][1] < a.floor:
                prompts.append(None); cand_lists.append(cands); continue
            exact = [n for n, c in enumerate(cands) if norm(items[c[0][2]]["canonical"]) == norm(items[i]["canonical"])]
            if exact:   # identical normalized text: cached decision, no judge call
                prompts.append(("EXACT", exact[0] + 1)); cand_lists.append(cands); continue
            ctext = "\n".join(f"{n+1}. {items[c[0][2]]['canonical']}" for n, c in enumerate(cands))
            prompts.append(JUDGE_TMPL.format(rule=JUDGE_RULE[a.q], new=items[i]["canonical"],
                                             cands=ctext, unit=UNIT[a.q]))
            cand_lists.append(cands)
        ans, retry = {}, []
        for n, p in enumerate(prompts):
            if isinstance(p, tuple):
                ans[n] = (p[1], "exact")
        idx = [n for n, p in enumerate(prompts) if isinstance(p, str)]
        if a.think:
            outs = lm.run([prompts[n] for n in idx], thinking=True, max_tokens=a.think_tokens) if idx else []
            for n, (txt, trunc) in zip(idx, outs):
                m = re.findall(r"ANSWER:\s*(\d+)", txt.split("</think>")[-1])
                if m and not trunc:
                    ans[n] = (int(m[-1]), "think")
                else:
                    retry.append(n)
        else:
            retry = idx
        if retry:
            outs2 = lm.run([prompts[n] for n in retry], thinking=False, max_tokens=3, prefill="ANSWER:")
            for n, (txt, _) in zip(retry, outs2):
                m = re.match(r"\s*(\d+)", txt)
                how = ("fallback_nothink" if a.think else "nothink") if m else "unparsed"
                ans[n] = (int(m.group(1)) if m else 0, how)
        for pos, i in enumerate(rnd):          # resolve in order (earlier items first)
            k, how = ans.get(pos, (0, "floor" if cand_lists[pos] else "first"))
            cands = cand_lists[pos]
            if 1 <= k <= len(cands):
                (kind, ref, _), sim = cands[k - 1]
                tid = ref if kind == "T" else assign[ref]
            else:
                tid, sim = len(leaders), (cands[0][1] if cands else None)
                leaders.append(items[i]["canonical"]); leader_item.append(i)
            assign[i] = tid
            log.append({"item": i, "type_id": tid, "choice": k, "how": how,
                        "top_sim": cands[0][1] if cands else None,
                        "cands": [[c[0][0], c[0][1], round(c[1], 3)] for c in cands]})
        print(f"round {r0//a.round+1}: items {r0+len(rnd)}/{len(valid)}, types {len(leaders)}, "
              f"retries {len(retry)}, {time.time()-t0:.0f}s", flush=True)
    with open(DATA / f"{a.q}_types.jsonl", "w") as f:
        for i, it in enumerate(items):
            extra = {k: it[k] for k in ("model", "batch_size", "item_position") if k in it}
            f.write(json.dumps({**extra, "stream": it["stream"], "call_index": it["call_index"],
                                "valid": it["valid"], "type_id": assign.get(i)}) + "\n")
    with open(DATA / f"{a.q}_judge_log.jsonl", "w") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    with open(DATA / f"{a.q}_leaders.json", "w") as f:
        json.dump(leaders, f, indent=0)


def cmd_recheck(a):
    """Representative re-check for missed merges: each type leader is judged (no thinking)
    against its 5 nearest other leaders above the floor; 'same' answers are unioned.
    Writes {q}_types_recheck.jsonl; merged types keep the smallest original id, so the
    per-type features of that id are reused."""
    items = [json.loads(l) for l in open(DATA / f"{a.q}_items.jsonl")]
    E = np.load(DATA / f"{a.q}_emb.npy")
    types = [json.loads(l) for l in open(DATA / f"{a.q}_types.jsonl")]
    leaders = json.load(open(DATA / f"{a.q}_leaders.json"))
    T = len(leaders)
    leader_item = [None] * T
    for i, r in enumerate(types):
        t = r["type_id"]
        if t is not None and leader_item[t] is None and items[i]["canonical"] == leaders[t]:
            leader_item[t] = i
    L = E[leader_item]
    S = L @ L.T
    np.fill_diagonal(S, -1)
    prompts, cands = [], []
    for t in range(T):
        nb = [int(u) for u in np.argsort(-S[t])[:5] if S[t, u] >= a.floor]
        if not nb:
            continue
        ctext = "\n".join(f"{n+1}. {leaders[u]}" for n, u in enumerate(nb))
        prompts.append(JUDGE_TMPL.format(rule=JUDGE_RULE[a.q], new=leaders[t], cands=ctext, unit=UNIT[a.q]))
        cands.append((t, nb))
    lm = LM()
    outs = lm.run(prompts, thinking=False, max_tokens=3, prefill="ANSWER:")
    parent = list(range(T))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    log, merges = [], 0
    for (t, nb), (txt, _) in zip(cands, outs):
        m = re.match(r"\s*(\d+)", txt)
        k = int(m.group(1)) if m else 0
        if 1 <= k <= len(nb):
            ra, rb = find(t), find(nb[k - 1])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb); merges += 1
        log.append({"type": t, "nb": nb, "choice": k})
    with open(DATA / f"{a.q}_types_recheck.jsonl", "w") as f:
        for r in types:
            f.write(json.dumps({**r, "type_id": find(r["type_id"]) if r["type_id"] is not None else None}) + "\n")
    with open(DATA / f"{a.q}_recheck_log.jsonl", "w") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    print(f"recheck {a.q}: {T} types, {len(prompts)} judged, {merges} merges -> {len({find(t) for t in range(T)})} types")


def cmd_features(a):
    leaders = json.load(open(DATA / f"{a.q}_leaders{a.tag}.json"))
    lm = LM()
    res = lm.run([FEAT.format(what=WHAT[a.q], text=t) for t in leaders], thinking=False, max_tokens=60)
    keys = ["familiarity", "specialization", "combination", "specificity"]
    with open(DATA / f"{a.q}_features{a.tag}.jsonl", "w") as f:
        bad = 0
        for t, (txt, _) in enumerate(res):
            j = parse_json(txt) or {}
            v = {k: j.get(k) for k in keys}
            if not all(isinstance(x, int) and 1 <= x <= 5 for x in v.values()):
                bad += 1
                v = {k: 3 for k in keys}
            f.write(json.dumps({"type_id": t, **v}) + "\n")
    print("features", len(leaders), "unparsed->neutral", bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["canon", "canon_items", "embed", "cluster", "recheck", "features"])
    ap.add_argument("--data", default=None, help="data directory (default ./data)")
    ap.add_argument("--src", help="pooled item table for canon_items")
    ap.add_argument("--cache", nargs="*", help="calls.jsonl:items.jsonl pairs to reuse")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--tag", default="", help="leaders/features file suffix, e.g. _thr10")
    ap.add_argument("--q", required=True)
    ap.add_argument("--calls")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--floor", type=float, default=0.45)
    ap.add_argument("--round", type=int, default=32)
    ap.add_argument("--think_tokens", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.data:
        DATA = Path(a.data).resolve()
    {"canon": cmd_canon, "canon_items": cmd_canon_items, "embed": cmd_embed, "cluster": cmd_cluster,
     "recheck": cmd_recheck, "features": cmd_features}[a.cmd](a)
