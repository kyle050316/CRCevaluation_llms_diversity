"""Why do the natural LLM lists fail?  Dependence diagnostics that use the hidden labels.

usage: python -I diag_dep.py RAW_DIR WORK_DIR LINKED_PKL OUT_JSON A=OUTPUT_JSONL B=OUTPUT_JSONL [C=... ...]
(use NAME=- for a list without raw text, e.g. the rule-based list)
For every pair of the given lists (among true facts only):
  - marginal odds ratio of capture, and conditional odds ratio given Z (logistic R_B ~ R_A + Z)
  - Mantel-Haenszel odds ratio within relations
For every list: a linking audit of true facts the list missed (is the tail named in the raw output anyway?)
Per relation: where the facts missed by all lists sit.
"""
import itertools
import json
import re
import sys
import unicodedata
import warnings

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import crc  # noqa: E402

RAW, WORK, PKL, OUT = sys.argv[1:5]
lists = dict(a.split("=", 1) for a in sys.argv[5:])
items = pd.read_pickle(PKL).reset_index(drop=True)
ents = json.load(open(f"{RAW}/codex_repo/data/entities/en/entities.json"))
rels = json.load(open(f"{RAW}/codex_repo/data/relations/en/relations.json"))
aliases = json.load(open(f"{WORK}/tail_aliases.json"))
X = crc.design(items)
pos = items.label.values == 1
res = {"pairs": {}, "linking_audit": {}}


def odds(a, b):
    n11, n10 = np.sum(a & b), np.sum(a & ~b)
    n01, n00 = np.sum(~a & b), np.sum(~a & ~b)
    return (n11 + .5) * (n00 + .5) / ((n10 + .5) * (n01 + .5))


def mh_or(a, b, strata):
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        n = m.sum()
        aa, bb = a[m], b[m]
        num += np.sum(aa & bb) * np.sum(~aa & ~bb) / n
        den += np.sum(aa & ~bb) * np.sum(~aa & bb) / n
    return num / den if den > 0 else np.inf


for A, B in itertools.combinations(lists, 2):
    a = items.loc[pos, f"R_{A}"].values.astype(bool)
    b = items.loc[pos, f"R_{B}"].values.astype(bool)
    Xp = X[pos]
    m = LogisticRegression(C=10, max_iter=5000).fit(np.column_stack([Xp, a]), b)
    pA, pB = a.mean(), b.mean()
    res["pairs"][f"{A}+{B}"] = dict(
        capA=float(pA), capB=float(pB), cap_union=float((a | b).mean()),
        cap_union_if_indep=float(1 - (1 - pA) * (1 - pB)),
        OR_marginal=float(odds(a, b)), OR_given_Z=float(np.exp(m.coef_[0][-1])),
        OR_MH_relation=float(mh_or(a, b, items.r.values[pos])))
    tp = pos & (items.g.values == 1)
    a2 = items.loc[tp, f"R_{A}"].values.astype(bool)
    b2 = items.loc[tp, f"R_{B}"].values.astype(bool)
    m2 = LogisticRegression(C=10, max_iter=5000).fit(np.column_stack([X[tp], a2]), b2)
    res["pairs"][f"{A}+{B}"]["OR_given_Z_gTP"] = float(np.exp(m2.coef_[0][-1]))


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"^the ", "", re.sub(r"\s+", " ", s).strip())


rng = np.random.default_rng(0)
for name, path in lists.items():
    if path == "-":   # non-LLM list: no raw text to audit
        continue
    text = {json.loads(l)["qid"]: json.loads(l)["text"] for l in open(path)}
    missed = np.flatnonzero(pos & (items[f"R_{name}"].values == 0))
    smp = rng.choice(missed, size=min(400, len(missed)), replace=False)
    n_sub = n_fuzzy = n_empty = 0
    examples = []
    for i in smp:
        h, r, t = items.h[i], items.r[i], items.t[i]
        raw = text.get(f"{h}|{r}", "")
        nt = " " + norm(raw) + " "
        names = {norm(n) for n in [ents[t]["label"]] + aliases.get(t, []) if len(norm(n)) > 2}
        if norm(raw) in ("", "none"):
            n_empty += 1
            continue
        if any(f" {n} " in nt for n in names):
            n_sub += 1
            examples.append((ents[h]["label"], rels[r]["label"], ents[t]["label"], raw[:200]))
        elif any(fuzz.partial_ratio(n, nt) >= 90 for n in names if len(n) > 4):
            n_fuzzy += 1
    res["linking_audit"][name] = dict(
        missed_true=int(len(missed)), sampled=int(len(smp)), output_empty=n_empty / len(smp),
        tail_named_verbatim=n_sub / len(smp), tail_named_fuzzy=n_fuzzy / len(smp),
        examples=examples[:6])

anyc = np.zeros(len(items), bool)
for name in lists:
    anyc |= items[f"R_{name}"].values == 1
pr = items[pos].assign(any=anyc[pos]).groupby("r").agg(K=("label", "size"), cap_any=("any", "mean"))
pr["missed"] = (pr.K * (1 - pr.cap_any)).round().astype(int)
pr["share_of_missed"] = pr.missed / pr.missed.sum()
pr["label"] = [rels[r]["label"] for r in pr.index]
res["per_relation_missed"] = pr.sort_values("missed", ascending=False).head(12).round(3).to_dict("index")
res["capture_any_by_tail_in_intro"] = items[pos].assign(any=anyc[pos]).groupby("cov_t_in_h")["any"].agg(
    ["size", "mean"]).round(3).to_dict("index")
res["capture_any_overall"] = float(anyc[pos].mean())
json.dump(res, open(OUT, "w"), indent=1, default=float)

print(pd.DataFrame(res["pairs"]).T.round(3).to_string())
print()
print(pd.DataFrame({k: {c: v for c, v in d.items() if c != "examples"}
                    for k, d in res["linking_audit"].items()}).T.round(3).to_string())
print(f"\ncapture by any list: {res['capture_any_overall']:.3f}")
print(pr.sort_values("missed", ascending=False).head(12).round(3).to_string())
print("\nby tail-in-intro:", res["capture_any_by_tail_in_intro"])
for name, d in res["linking_audit"].items():
    for ex in d["examples"][:3]:
        print(name, "|", ex[0], "|", ex[1], "|", ex[2], "||", ex[3].replace("\n", " / ")[:160])
