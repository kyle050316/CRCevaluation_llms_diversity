"""Validation only (uses the truth T): how accurate is the two-list pi-hat(Z)?

pi-hat is fitted exactly as in run_two.py (multinomial LR of the capture pattern on the observed pool, two folds by
drug, 5 random splits, C = 0.5, pi = s11 / (s11 + s10 s01) clipped at 0.05), but it is then evaluated at the Z of
EVERY true pair in T, including the pairs missed by both lists. Compared with the actual capture indicator
I = 1{pair on A or B}:
  - calibration: true pairs binned by pi-hat, mean pi-hat vs share captured;
  - per model: mean pi-hat over the model's correct pairs vs the share of them captured (Assumption 3 + exact pi
    make the two equal).
X is built on T and its continuous columns are re-standardised with the pool rows' mean / sd, which reproduces the
standardisation run_two.py uses when it builds X on the pool alone.

usage: python -I diag_pi_accuracy.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_crc as R  # noqa: E402
import run_crc3 as R3  # noqa: E402

BUILDERS = ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]
ZVAR = {"base": ([], False), "probe": (["qwen7", "llama8"], False), "lit": ([], True),
        "probe_lit": (["qwen7", "llama8"], True)}
N_BINS = 10


def pi_on_T(XT, pat_T, in_pool, drug_T, n_rep=5, seed=0, C=0.5):
    """cross-fitted pattern model trained on pool rows, evaluated on all rows of T"""
    us = np.unique(drug_T[in_pool])
    rng = np.random.default_rng(seed)
    S = np.zeros((len(XT), 3))
    for _ in range(n_rep):
        half = set(rng.permutation(us)[: len(us) // 2])
        a = np.array([d in half for d in drug_T])
        seen = np.array([d in set(us) for d in drug_T])
        for te in (a, ~a):
            tr = (~te) & in_pool
            clf = LogisticRegression(C=C, max_iter=3000).fit(XT[tr], pat_T[tr])
            pr = np.zeros((len(XT), 3)); pr[:, clf.classes_] = clf.predict_proba(XT)
            # rows of drugs in the test half get this model; drugs with no pool row get the mean of both halves
            S[te & seen] += pr[te & seen]
            S[~seen] += 0.5 * pr[~seen]
    S /= n_rep
    q1, q2, q12 = S[:, 0] + S[:, 2], S[:, 1] + S[:, 2], S[:, 2]
    return np.clip(q12 / np.maximum(q1 * q2, 1e-12), R3.PI_MIN, 1.0)


def main():
    T = R.truth()["T"]
    Tl = sorted(T)
    drug_T = np.array([p[0] for p in Tl])
    B = R3.load_set3("LR") & T
    Ms = {bn: R3.load_set3(bn) for bn in BUILDERS}
    hits = {bn: np.array([p in Ms[bn] for p in Tl]) for bn in BUILDERS}
    out = []
    for a in ("BXh2", "BXh1"):
        A = R3.load_set3(a) & T
        inA = np.array([p in A for p in Tl]); inB = np.array([p in B for p in Tl])
        cap = inA | inB
        pat = np.where(inA & ~inB, 0, np.where(inB & ~inA, 1, 2))
        for z, (probes, held) in ZVAR.items():
            R.PROBES[:] = probes; R3.HELDOUT_LIT = held
            XT, _, names = R3.build_X(Tl, (a, "LR"))
            cont = [i for i, n in enumerate(names)
                    if not n.startswith("g_") and n != "lit_has_treat" and not n.endswith("_pos")]
            mu, sd = XT[cap][:, cont].mean(0), XT[cap][:, cont].std(0) + 1e-9
            XT[:, cont] = (XT[:, cont] - mu) / sd
            pi = pi_on_T(XT, pat, cap, drug_T)
            qs = np.quantile(pi, np.linspace(0, 1, N_BINS + 1))
            b = np.clip(np.searchsorted(qs, pi, side="right") - 1, 0, N_BINS - 1)
            bins = [{"pi_hat": float(pi[b == k].mean()), "captured": float(cap[b == k].mean()), "n": int((b == k).sum())}
                    for k in range(N_BINS) if (b == k).any()]
            per = {bn: {"pi_hat": float(pi[hits[bn]].mean()), "captured": float(cap[hits[bn]].mean()),
                        "n_correct": int(hits[bn].sum())} for bn in BUILDERS}
            r = {"A": a, "Z": z, "mean_pi_hat_T": float(pi.mean()), "captured_T": float(cap.mean()),
                 "mean_pi_hat_pool": float(pi[cap].mean()), "N_hat": float((1 / pi[cap]).sum()), "N": len(Tl),
                 "share_pool_at_floor": float((pi[cap] <= R3.PI_MIN + 1e-12).mean()), "bins": bins, "per_model": per}
            out.append(r)
            print(a, z, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)},
                  {bn: (round(v["pi_hat"], 3), round(v["captured"], 3)) for bn, v in per.items()}, flush=True)
    json.dump(out, open(R3.ROOT / "results/pi_accuracy.json", "w"), indent=1)


if __name__ == "__main__":
    main()
