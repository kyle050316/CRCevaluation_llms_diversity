"""Label-free Z: the base design plus fact-level information (same construction as z_eval.py).

build(items, A, B, pop_path, score_dir) -> (X_old, X_new, group_names)
The two lists being evaluated (A, B; all six LLM lists when one of them is 'llmall') never contribute features.
"""
import json
import os

import numpy as np
import pandas as pd

import crc

LLM = ["qwen", "llama", "qtext", "qmem", "ltext", "lmem"]


def add_merged(items):
    for c in ["R", "W"]:
        items[f"{c}_llmall"] = items[[f"{c}_{n}" for n in LLM]].max(axis=1)
    return items


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1)


def build(items, A, B, pop_path, score_dir):
    used = {A, B} | (set(LLM) if "llmall" in (A, B) else set())
    groups = {"g": np.column_stack([_z(items.s_fwd), _z(items.g_score)])}
    if os.path.exists(pop_path):
        pop = json.load(open(pop_path))
        f = lambda ids, k: np.log1p([pop.get(i, {}).get(k, 0) for i in ids])  # noqa: E731
        groups["pop"] = np.column_stack([_z(f(items.h, "n_wiki")), _z(f(items.t, "n_wiki")),
                                         _z(f(items.h, "n_sitelinks")), _z(f(items.t, "n_sitelinks"))])
    if "struct" not in used:
        groups["rule"] = np.column_stack([_z(items.S_struct), (items.S_struct > 0).astype(float)])
    cols = []
    for n in [n for n in LLM + ["struct"] if n not in used]:
        cols.append(((items[f"R_{n}"] + items[f"W_{n}"]) > 0).astype(float).values)
        if f"RK_{n}" in items:
            rk = items[f"RK_{n}"].values
            cols += [np.where(rk > 0, 1 / np.maximum(rk, 1), 0), _z(np.log1p(items[f"NL_{n}"].values))]
    if cols:
        groups["lists"] = np.column_stack(cols)
    for m in ["llama", "qwen"]:
        p = f"{score_dir}/{m}_scores.jsonl"
        if os.path.exists(p):
            sc = pd.read_json(p, lines=True).set_index("i").loc[np.arange(len(items))]
            jl = (sc.j_lp_yes - sc.j_lp_no).clip(-20, 20)
            groups[m] = np.column_stack([_z(sc.qa_mean), _z(sc.qa_sum), _z(sc.qa_first), _z(sc.qa_end), _z(jl)])
    X_old = crc.design(items)
    order = [k for k in ["g", "pop", "rule", "lists", "llama", "qwen"] if k in groups]
    X_new = np.column_stack([X_old] + [groups[k] for k in order])
    return X_old, X_new, order
