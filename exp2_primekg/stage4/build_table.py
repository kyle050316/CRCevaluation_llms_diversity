"""Stage 4, step 1: the analysis table. One row per true (drug, disease) pair with everything the estimate needs.

Needs work/ and raw/ (not in the repository); run.py and figure.py only need the two files written here.

Lists (membership of the true pair, i.e. the verified lists):
  t0..t7   number of papers with a PubTator3 'treat' relation for the pair in each of the 8 random paper buckets
           (scripts/build_bx_split.py). List 1 uses two of the buckets, the other six give the literature count.
  OM0, OM1 the OpenAI model lists the disease for the drug from memory, first / second sample (lists/openai_memory.py)
  QM       Qwen2.5-7B lists it from memory (scripts/colab/llm_mem.sh)
  Disease names in the model outputs are matched with the rule lexicon (scripts/lexicon.py) and, for names it cannot
  match, with the second-stage name map (lists/name_map.py).
Features of the capture model (none uses PrimeKG):
  drug_papers, dis_papers   number of PubMed papers in which PubTator3 annotates the drug / the disease
  g_C01..g_C26, g_F03       MeSH category of the disease
  term_entry, term_tree, term_folded, term_depth
                            facts about the disease term in the vocabulary: number of entry terms (synonyms), number of
                            positions in the MeSH tree, number of MeSH descriptors folded into the term, smallest depth
Evaluated models: hit_<model> (the model predicts the pair), kr_drug (the drug is one RotatE was asked about).

writes data/pairs.csv.gz and data/model_counts.csv (number of predicted pairs of each model, by drug)
usage: python -I stage4/build_table.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402
from lexicon import Lexicon, base as norm  # noqa: E402
from parse_llm import parse_names  # noqa: E402

MODELS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
W = ROOT / "work/stage4"


def read_list(raw, lx, name_map, key):
    """{cell: set of (drug, disease)} from a raw generation file; key(qid) names the cell (for example the sample)"""
    out = defaultdict(set)
    for line in open(raw):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = re.sub(r"<think>.*?</think>", "", r.get("text") or "", flags=re.S)
        for n in parse_names(text):
            uis, how = lx.lookup(n)
            if how == "unmatched" and norm(n) in name_map:
                uis = tuple(u for u in name_map[norm(n)] if u in lx.universe)
            for u in uis:
                out[key(r["qid"])].add((r["drug"], u))
    return {k: R.clean(v) for k, v in out.items()}


def term_facts(diseases):
    cats = R.mesh_cats(); n_entry = defaultdict(int); cur, ui = 0, None
    for line in open(ROOT / "raw/mapping/d2025.bin", encoding="utf-8", errors="replace"):
        if line.startswith("*NEWRECORD"):
            if ui:
                n_entry[ui] = cur
            cur, ui = 0, None
        elif line.startswith("ENTRY = ") or line.startswith("PRINT ENTRY = "):
            cur += 1
        elif line.startswith("UI = "):
            ui = line[5:].strip()
    if ui:
        n_entry[ui] = cur
    n_folded = defaultdict(int)
    for v in json.load(open(ROOT / "work/lift.json")).values():
        for x in v:
            n_folded[x] += 1
    tree = lambda s: [t for t in cats.get(s, []) if t[:3] in R.CATS]
    return pd.DataFrame({"term_entry": [n_entry[s] for s in diseases], "term_tree": [len(tree(s)) for s in diseases],
                         "term_folded": [n_folded[s] for s in diseases], "term_depth": [min([t.count(".") + 1 for t in tree(s)] or [0]) for s in diseases]})


def main():
    pairs = sorted(R.truth()["T"]); drugs = [p[0] for p in pairs]; dis = [p[1] for p in pairs]
    df = pd.DataFrame({"drug": drugs, "dis": dis})
    b = pd.read_parquet(ROOT / "work/pubtator_buckets.parquet").set_index(["drug", "dis"])
    df[[f"t{i}" for i in range(8)]] = b[[f"t{i}" for i in range(8)]].reindex(pairs).fillna(0).values.astype(int)
    lx = Lexicon(); name_map = json.load(open(W / "name_map.json"))
    om = read_list(W / "out_openai_mem.jsonl", lx, name_map, lambda q: q.split("#")[-1])
    qm = read_list(ROOT / "work/raw_llm/out_qwen7_mem.jsonl", lx, name_map, lambda q: "all")
    for col, s in (("OM0", om["s0"]), ("OM1", om["s1"]), ("QM", qm["all"])):
        df[col] = [int(p in s) for p in pairs]
    _, _, dp, sp = R.node_feats()
    df["drug_papers"] = dp.reindex(drugs).fillna(0).values.astype(int); df["dis_papers"] = sp.reindex(dis).fillna(0).values.astype(int)
    cats = R.mesh_cats()
    for c in R.CATS:
        df["g_" + c] = [int(any(t.startswith(c) for t in cats.get(u, []))) for u in dis]
    df = pd.concat([df, term_facts(dis)], axis=1)
    sets = {g: R3.load_set3(g) for g in MODELS}
    for g in MODELS:
        df["hit_" + g] = [int(p in sets[g]) for p in pairs]
    ranked = set(json.load(open(ROOT / "work/kge/kge_rotate.json")))
    df["kr_drug"] = [int(d in ranked) for d in drugs]
    df.to_csv(HERE / "data/pairs.csv.gz", index=False)
    cnt = pd.DataFrame({g: pd.Series([p[0] for p in sets[g]]).value_counts() for g in MODELS}).fillna(0).astype(int)
    cnt.index.name = "drug"; cnt.sort_index().to_csv(HERE / "data/model_counts.csv")
    K = df[[f"t{i}" for i in range(8)]].sum(1)
    print("true pairs:", len(df), "| drugs:", df.drug.nunique(), "| diseases:", df.dis.nunique(), "| no 'treat' paper at all:", int((K == 0).sum()))
    print("share of the true pairs on each list: PubTator all papers %.3f, one bucket %.3f, OpenAI memory %.3f, Qwen-7B memory %.3f"
          % ((K > 0).mean(), (df.t0 > 0).mean(), (df.OM0 | df.OM1).mean(), df.QM.mean()))
    print("predictions per model:", cnt.sum().to_dict()); print("correct:", {g: int(df["hit_" + g].sum()) for g in MODELS})


if __name__ == "__main__":
    main()
