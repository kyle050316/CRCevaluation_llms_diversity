"""List 2, name matching: a second stage for disease names the rule lexicon (scripts/lexicon.py) cannot match.

About 30% of the names written by the models are not matched by the rules. For each of them the 10 nearest names of the
disease vocabulary are found with an embedding model (BAAI/bge-m3) and an LLM picks one of them or none. This recovers
85% of the unmatched names and raises the share of true pairs on every LLM list by 3 to 15 points.
No truth is used: the vocabulary is MeSH + Mondo names, the choice is made by an LLM that sees only the names.

  python stage4/lists/name_map.py vocab                         (needs torch and a local copy of BAAI/bge-m3)
      embeds every MeSH / Mondo disease name that maps into the disease vocabulary -> work/stage4/voc.json, voc_bge.npy
  python stage4/lists/name_map.py prompts RAW1.jsonl RAW2.jsonl ...
      collects the unmatched names in the raw generations, finds their candidates and writes one multiple-choice
      question per name -> work/stage4/prompts_map.jsonl, map_cands.json
      (answer them with any generation script, e.g. scripts/colab/gen_vllm.py; stage 4 used Qwen3.5-9B)
  python stage4/lists/name_map.py apply OUT_MAP.jsonl
      reads the answers -> work/stage4/name_map.json  {normalised name: [MeSH UIs]}
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "work/stage4"
sys.path.insert(0, str(ROOT / "scripts"))
from lexicon import Lexicon, base  # noqa: E402
from parse_llm import parse_names  # noqa: E402

Q = ('Condition name written by a model: "{name}"\n\nCandidate standard disease terms:\n{cands}\n\n'
     "Choose the candidate that names the same condition, or the closest broader disease category that clearly includes it. "
     "Answer with the number only. Answer 0 if no candidate fits.")


def embed(texts, bs=128):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    os.environ["HF_HUB_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained("BAAI/bge-m3", local_files_only=True).eval().to(dev)
    out = []
    with torch.inference_mode():
        for j in range(0, len(texts), bs):
            t = tok(texts[j:j + bs], padding=True, truncation=True, max_length=48, return_tensors="pt").to(dev)
            out.append(torch.nn.functional.normalize(model(**t).last_hidden_state[:, 0], dim=-1).float().cpu().numpy())
            if (j // bs) % 50 == 0:
                print("embedded", j, "/", len(texts), flush=True)
    return np.vstack(out).astype(np.float32)



def vocab():
    import numpy as np
    uni = set(json.load(open(ROOT / "work/truth.json"))["disease_universe"]); voc = {}
    for f in ["work/disease_name2ui.json", "work/mondo_name2ui.json"]:   # MeSH first, then Mondo; no PrimeKG node names
        for k, v in json.load(open(ROOT / f)).items():
            u = sorted(set(v) & uni); k = " ".join(k.lower().split())
            if u and k not in voc and len(k) <= 120:
                voc[k] = u
    names = sorted(voc); W.mkdir(parents=True, exist_ok=True)
    json.dump({"names": names, "uis": [voc[n] for n in names]}, open(W / "voc.json", "w"))
    print("vocabulary names:", len(names), flush=True)
    np.save(W / "voc_bge.npy", embed(names))


def unmatched(raws):
    lx = Lexicon(); names = {}
    for raw in raws:
        for l in open(raw):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            text = re.sub(r"<think>.*?</think>", "", r.get("text") or "", flags=re.S)
            for n in parse_names(text):
                b = base(n)
                if 2 < len(b) <= 120 and b not in names and lx.lookup(n)[1] == "unmatched":
                    names[b] = n
    return names


def prompts(raws):
    import numpy as np
    voc = json.load(open(W / "voc.json")); V = np.load(W / "voc_bge.npy")
    done = json.load(open(W / "map_cands.json")) if (W / "map_cands.json").exists() else {}
    names = [b for b in unmatched(raws) if b not in done]
    print("new unmatched names:", len(names), "| already prepared:", len(done), flush=True)
    if names:
        E = embed(names)
        for s in range(0, len(names), 2000):
            sim = E[s:s + 2000] @ V.T
            top = np.argsort(-sim, axis=1)[:, :40]
            for i, b in enumerate(names[s:s + 2000]):
                cands, seen = [], set()
                for j in top[i]:
                    u = tuple(voc["uis"][j])
                    if u not in seen:
                        seen.add(u); cands.append([voc["names"][j], list(u), float(sim[i, j])])
                    if len(cands) == 10:
                        break
                done[b] = cands
        json.dump(done, open(W / "map_cands.json", "w"))
    with open(W / "prompts_map.jsonl", "w") as f:
        for b, cands in done.items():
            f.write(json.dumps({"qid": b, "drug": None, "prompt": Q.format(name=b, cands="\n".join(f"{i + 1}. {c[0]}" for i, c in enumerate(cands)))}) + "\n")
    print("wrote", len(done), "matching prompts")


def apply(out):
    cands = json.load(open(W / "map_cands.json")); m = {}; n = zero = 0
    for l in open(out):
        r = json.loads(l); text = re.sub(r"<think>.*?</think>", "", r.get("text") or "", flags=re.S)
        g = re.search(r"\d+", text); n += 1
        k = int(g.group(0)) if g else 0
        if 1 <= k <= len(cands.get(r["qid"], [])):
            m[r["qid"]] = cands[r["qid"]][k - 1][1]
        else:
            zero += 1
    json.dump(m, open(W / "name_map.json", "w"))
    print("answers", n, "| matched", len(m), "| no candidate fits", zero)


if __name__ == "__main__":
    if sys.argv[1] == "vocab":
        vocab()
    elif sys.argv[1] == "prompts":
        prompts(sys.argv[2:])
    else:
        apply(sys.argv[2])
