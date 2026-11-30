"""Full-pool comparison of the 20-ideas-per-call pairs, Q1. CPU only, no API calls.
Pairs (diagnose_overlap.PAIRS20): gpt-6.2-sol vs gpt-5.4 (data/gpt_pair) and gpt-6.2-sol vs claude-opus-5-5
(data/claude_pair). Each pair has its own joint type mapping, so gpt-6.2-sol's counts differ a little between them.
All M = 600 calls per model (a common budget). Point estimates only. For their spread, use the sub-runs of
diagnose_overlap.py and diagnose_total_overlap.py at B = 300; a plain bootstrap over calls is invalid for distinct
counts (docs/overlap_target.md, section 4).
Per model:
    types/call   mean number of distinct types in one call (20 ideas asked)
    n            observed types in M calls; f1 = types seen in exactly one call
    theta_2      expected types in 2M calls, S-DRK on 10 lists (mean over 20 random partitions)
    N_lb         Chao lower bound of the number of types the model can produce (every call its own list)
Pair:
    s            types both models produced in M calls; mass = share of a model's valid ideas in those types
    cap_2        theta^cap_2, expected shared types when both make 2M calls: direct and inclusion-exclusion
    J_2, C_2     from the direct cap_2: C_{n|m} = share of m's ideas that n also produces
    Ncap_lb      lower bound of the number of types both can produce, s + A + D + E (docs section 6)
    J_inf, C_inf from Ncap_lb and the two N_lb
Usage: compare_models.py [gpt] [claude]   Writes data/model_comparison.json.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_overlap import PAIRS20, TAGS, load_pair, sdrk, direct_cap
from diagnose_total_overlap import shared_terms, chao_N
from estimate_total import caught

PARTS = 20
rng = np.random.default_rng(23)


def per_model(P, T, items):
    M = len(P)
    R = caught(P, M, T)
    n = int((R > 0).sum())
    perms = [rng.permutation(M) for _ in range(PARTS)]
    return {"calls": M, "ideas": int(items), "types_per_call": float(np.mean([len(c) for c in P])), "n": n,
            "f1": int((R == 1).sum()), "theta_2": float(np.mean([sdrk(P, 10, T, p)["2"] for p in perms])),
            "N_lb": float(chao_N(R, M))}, perms


def item_mass(d, tag, stream, shared):
    """Share of the stream's valid ideas whose type is in `shared`, and the number of valid ideas."""
    k = tot = 0
    for line in open(f"{d}/q1_types{tag}.jsonl"):
        r = json.loads(line)
        if r["stream"] == stream and r["valid"] and r["type_id"] is not None and r["type_id"] >= 0:
            tot += 1
            k += r["type_id"] in shared
    return k / tot, tot


def compare(kind, tag):
    d, sa, sb, name, models = PAIRS20[kind]
    T, P = load_pair(d, tag)
    Pm, Pn = P[sa], P[sb]
    M = min(len(Pm), len(Pn))
    Pm, Pn = Pm[:M], Pn[:M]
    X, Y = caught(Pm, M, T), caught(Pn, M, T)
    shared = set(np.where((X > 0) & (Y > 0))[0].tolist())
    mass_m, ideas_m = item_mass(d, tag, sa, shared)
    mass_n, ideas_n = item_mass(d, tag, sb, shared)
    am, perms = per_model(Pm, T, ideas_m)
    an, _ = per_model(Pn, T, ideas_n)
    joint = [np.union1d(a, b) for a, b in zip(Pm, Pn)]
    dc = np.mean([direct_cap(Pm, Pn, 10, T, p)["2"] for p in perms])
    ie = np.mean([sdrk(Pm, 10, T, p)["2"] + sdrk(Pn, 10, T, p)["2"] - sdrk(joint, 10, T, p)["2"] for p in perms])
    s, A, D, E = shared_terms(X, Y, M)
    ncap = s + A + D + E
    out = {"pair": name, "kind": kind, "mapping": tag, "models": models, "m": am, "n": an,
           "shared": {"s": len(shared), "mass_m": mass_m, "mass_n": mass_n, "J_obs": len(shared) / len((np.where((X > 0) | (Y > 0))[0])),
                      "cap_2_direct": float(dc), "cap_2_ie": float(ie),
                      "J_2": float(dc / (am["theta_2"] + an["theta_2"] - dc)),
                      "C_n|m_2": float(dc / am["theta_2"]), "C_m|n_2": float(dc / an["theta_2"]),
                      "Ncap_lb": float(ncap), "J_inf": float(ncap / (am["N_lb"] + an["N_lb"] - ncap)),
                      "C_n|m_inf": float(ncap / am["N_lb"]), "C_m|n_inf": float(ncap / an["N_lb"])}}
    sh = out["shared"]
    print(f"{name}, {tag[1:]}: {M} calls each")
    for lab, a in ((models[0], am), (models[1], an)):
        print(f"  {lab:34s} types/call {a['types_per_call']:.1f}  n {a['n']}  f1 {a['f1']}  "
              f"theta_2 {a['theta_2']:.0f}  N_lb {a['N_lb']:.0f}")
    print(f"  shared {sh['s']} (mass {sh['mass_m']:.2f} / {sh['mass_n']:.2f}, J_obs {sh['J_obs']:.3f})  "
          f"cap_2 direct {sh['cap_2_direct']:.0f} ie {sh['cap_2_ie']:.0f}  J_2 {sh['J_2']:.3f}  "
          f"C_2 {sh['C_n|m_2']:.3f} / {sh['C_m|n_2']:.3f}  Ncap_lb {sh['Ncap_lb']:.0f}  J_inf {sh['J_inf']:.3f}  "
          f"C_inf {sh['C_n|m_inf']:.3f} / {sh['C_m|n_inf']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["gpt", "claude"]
    res = [compare(k, tag) for k in which for tag in TAGS if Path(f"{PAIRS20[k][0]}/q1_types{tag}.jsonl").exists()]
    json.dump(res, open("data/model_comparison.json", "w"), indent=1)
