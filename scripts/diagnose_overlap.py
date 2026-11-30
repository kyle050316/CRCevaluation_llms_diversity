"""Two-model idea overlap at a common budget, Q1. CPU only, no API calls. Method: docs/overlap_target.md.

World: each model's pool of real calls is its generating distribution. A sub-run draws B calls per model,
independently and with replacement. Both models' ideas share one type mapping. p_i^m is the share of model m's
pool calls that contain type i. Truth when each model makes tB calls (h = 1 - (1 - p)^(tB)):
    theta^m_t   = sum_i h_i^m
    theta^cup_t = sum_i 1 - (1 - h_i^m)(1 - h_i^n)
    theta^cap_t = theta^m_t + theta^n_t - theta^cup_t = sum_i h_i^m h_i^n
    J_t = theta^cap_t / theta^cup_t,   C_{n|m,t} = theta^cap_t / theta^m_t (share of m's ideas that n also has)
    t = inf: the pool-level sets (types with p > 0); this is the protocol's N-based target.
Estimators per sub-run. Each gives theta^m, theta^n and theta^cup; theta^cap then follows by inclusion-exclusion.
    obs       the observed sets at budget B (no extrapolation; unbiased only for t = 1)
    sdrk10    S-DRK J = 2 without X on K = 10 lists, D_hat = N2 [1 - (1 - n/N2)^t]. The union uses joint calls:
              call j of m together with call j of n, so list k of the union = list k of m plus list k of n
    sdrk2     the same with K = 2 lists
    sdrk10d   direct intersection on K = 10 lists, no inclusion-exclusion: |O_m & O_n| w_t(g_m) w_t(g_n), where
              g_m is the S-DRK capture rate of m among the types n saw (and back); union = m + n - cap
    gt        Good-Toulmin at t = 2, n + f1 - f2 + f3 - ..., with the union on summed per-call counts
    knowsum   n + SGT((t - 1) B more calls, k = 8), with the union on summed counts (protocol section 8)
    sdrkB     t = inf only: S-DRK lower bounds with every call its own list (Chao), then inclusion-exclusion
Pairs: Qwen3-4B default (8,000 calls) vs Qwen2.5-3B default (4,000), one idea per call (data/qwen_mech);
       gpt-6.2-sol (effort high) vs gpt-5.4 (effort none, T = 1), 600 calls each, 20 ideas per call (data/gpt_pair);
       gpt-6.2-sol vs claude-opus-5-5 (effort high), same prompt and size (data/claude_pair, its own joint mapping).
Type mappings: average-linkage cosine distance < 0.08, 0.12, 0.20, 0.25 (each when its file exists). At < 0.12 the
same idea phrased by the two GPT models often lands in different types (cross-model distance 0.12-0.27), so the
coarser cuts are the more realistic overlap regime.
Per budget, "bracket" is the share of sub-runs with direct <= truth <= inclusion-exclusion (both on K = 10 lists).
Usage: diagnose_overlap.py [qwen] [gpt] [claude]   Writes data/overlap_check_{qwen,gpt,claude}.json.
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_multilist import sgt
from estimate_total import caught, j2

TS = ("1", "2", "4", "11", "inf")
REPS = 200
TAGS = ("_thr08", "_thr12", "_thr20", "_thr25")   # type mappings (cosine distance cut), used when the file exists
QTY = ("m", "n", "cup", "cap", "J", "C_n|m", "C_m|n")
rng = np.random.default_rng(13)


def sets_to_quantities(m, n, cup):
    cap = m + n - cup
    return {"m": m, "n": n, "cup": cup, "cap": cap, "J": cap / cup if cup else np.nan,
            "C_n|m": cap / m if m else np.nan, "C_m|n": cap / n if n else np.nan}


def truth(pm, pn, B):
    out = {}
    for t in TS:
        hm, hn = ((pm > 0) * 1.0, (pn > 0) * 1.0) if t == "inf" else (1 - (1 - pm) ** (int(t) * B),
                                                                       1 - (1 - pn) ** (int(t) * B))
        out[t] = sets_to_quantities(hm.sum(), hn.sum(), (1 - (1 - hm) * (1 - hn)).sum())
    return out


def sdrk(calls, K, T, perm):
    R = caught(calls, K, T, perm)
    O = R > 0
    n = int(O.sum())
    N2 = j2(np.bincount(R[O], minlength=4), n, K)
    return {t: (N2 if t == "inf" else N2 * (1 - (1 - n / N2) ** int(t))) for t in TS}


def wt(g, t):
    return np.inf if (t == "inf" and g == 0) else (1 / g if t == "inf" else (1 - (1 - g) ** int(t)) / g)


def direct_cap(sa, sb, K, T, perm):
    """theta^cap_t = |O_a & O_b| w_t(g_a) w_t(g_b) (IPW over the types both models saw). g_a = S-DRK capture rate
    of model a among the types model b saw (b's captures are independent of a's given the type), and back."""
    Ra, Rb = caught(sa, K, T, perm), caught(sb, K, T, perm)
    ns = int(((Ra > 0) & (Rb > 0)).sum())
    if ns == 0:
        return {t: 0.0 for t in TS}
    g = []
    for R, other in ((Ra, Rb), (Rb, Ra)):
        sub = R[(other > 0) & (R > 0)]
        g.append(ns / j2(np.bincount(sub, minlength=4), ns, K))
    return {t: ns * wt(g[0], t) * wt(g[1], t) for t in TS}


def gt2(cnt):
    fa = np.bincount(cnt[cnt > 0])
    return float((cnt > 0).sum() + sum((-1) ** (r + 1) * fa[r] for r in range(1, len(fa))))


def one_subrun(Pm, Pn, T, B):
    sm = [Pm[j] for j in rng.integers(len(Pm), size=B)]
    sn = [Pn[j] for j in rng.integers(len(Pn), size=B)]
    joint = [np.union1d(a, b) for a, b in zip(sm, sn)]
    cm, cn = caught(sm, B, T), caught(sn, B, T)              # per-call incidence counts
    est = {}
    om, on = cm > 0, cn > 0
    for t in TS[:-1]:
        est[("obs", t)] = sets_to_quantities(om.sum(), on.sum(), (om | on).sum())
    perm = rng.permutation(B)
    for K, name in ((10, "sdrk10"), (2, "sdrk2")):
        dm, dn, du = sdrk(sm, K, T, perm), sdrk(sn, K, T, perm), sdrk(joint, K, T, perm)
        for t in TS:
            est[(name, t)] = sets_to_quantities(dm[t], dn[t], du[t])
        if K == 10:                                    # direct intersection; union = m + n - cap
            dc = direct_cap(sm, sn, K, T, perm)
            for t in TS:
                est[("sdrk10d", t)] = sets_to_quantities(dm[t], dn[t], dm[t] + dn[t] - dc[t])
    est[("gt", "2")] = sets_to_quantities(gt2(cm), gt2(cn), gt2(cm + cn))
    for t in TS[1:-1]:
        est[("knowsum", t)] = sets_to_quantities(sgt(cm, t=int(t) - 1), sgt(cn, t=int(t) - 1),
                                                 sgt(cm + cn, t=int(t) - 1))
    dm, dn, du = (sdrk(x, B, T, None) for x in (sm, sn, joint))
    est[("sdrkB", "inf")] = sets_to_quantities(dm["inf"], dn["inf"], du["inf"])
    return est


def run_pair(name, Pm, Pn, T, budgets):
    pm = np.bincount(np.concatenate(Pm), minlength=T) / len(Pm)
    pn = np.bincount(np.concatenate(Pn), minlength=T) / len(Pn)
    res = {"pair": name, "pool_calls": [len(Pm), len(Pn)], "budgets": []}
    for B in budgets:
        tr = truth(pm, pn, B)
        acc = {}
        for _ in range(REPS):
            for key, q in one_subrun(Pm, Pn, T, B).items():
                for k in QTY:
                    acc.setdefault(key, {}).setdefault(k, []).append(q[k])
        out = {"B": B, "truth": tr, "est": {}, "bracket": {}}
        for t in TS:       # share of sub-runs with direct <= truth <= inclusion-exclusion (both on K = 10 lists)
            lo, hi = (np.array(acc[(m, t)][k], float) for m, k in (("sdrk10d", "cap"), ("sdrk10", "cap")))
            jlo, jhi = (np.array(acc[(m, t)]["J"], float) for m in ("sdrk10d", "sdrk10"))
            out["bracket"][t] = {"cap": float(np.mean((lo <= tr[t]["cap"] + 1e-9) & (tr[t]["cap"] <= hi + 1e-9))),
                                 "J": float(np.mean((jlo <= tr[t]["J"] + 1e-12) & (tr[t]["J"] <= jhi + 1e-12))),
                                 "direct_le_truth": float(np.mean(lo <= tr[t]["cap"] + 1e-9)),
                                 "ie_ge_truth": float(np.mean(hi >= tr[t]["cap"] - 1e-9))}
        for (meth, t), d in acc.items():
            s = {}
            for k, v in d.items():
                v = np.array(v, float)
                r = v / tr[t][k]
                s[k] = {"med": float(np.nanmedian(v)), "ratio_med": float(np.nanmedian(r)),
                        "ratio_q10": float(np.nanquantile(r, .1)), "ratio_q90": float(np.nanquantile(r, .9)),
                        "q10": float(np.nanquantile(v, .1)), "q90": float(np.nanquantile(v, .9))}
            out["est"][f"{meth}|{t}"] = s
        res["budgets"].append(out)
        print(f"{name} B={B}  truth J: " + " ".join(f"t={t}:{tr[t]['J']:.3f}" for t in TS)
              + f"  cap t=2: {tr['2']['cap']:.0f}", flush=True)
        for key in sorted(out["est"], key=lambda k: (TS.index(k.split('|')[1]), k)):
            e = out["est"][key]
            print(f"   {key:14s} cap {e['cap']['ratio_med']:.2f} [{e['cap']['ratio_q10']:.2f},{e['cap']['ratio_q90']:.2f}]"
                  f"  J {e['J']['med']:.3f} (truth {tr[key.split('|')[1]]['J']:.3f})"
                  f"  m {e['m']['ratio_med']:.2f} n {e['n']['ratio_med']:.2f} cup {e['cup']['ratio_med']:.2f}",
                  flush=True)
        print("   bracket direct <= truth <= IE (share of sub-runs, cap / J): "
              + " ".join(f"t={t}:{out['bracket'][t]['cap']:.2f}/{out['bracket'][t]['J']:.2f}" for t in TS[1:]),
              flush=True)
    return res


def qwen_pairs():
    from diagnose_big import load
    from diagnose_mech import pool
    res = []
    for tag in TAGS:
        if not Path(f"data/qwen_mech/q1_types{tag}.jsonl").exists():
            continue
        d = load("data/qwen_mech", "q1", tag)
        T, ty, ioc = d["T"], d["ty"], d["item_of_call"]
        P = {pn: [np.array([ty[ioc[c]]]) if ioc[c] >= 0 else np.array([], int) for c in pool(d, pn)]
             for pn in ("default", "mod")}
        r = run_pair(f"Qwen3-4B vs Qwen2.5-3B, Q1, {tag[1:]}", P["default"], P["mod"], T, (100, 200, 400, 800))
        r.update(mapping=tag, models=["Qwen3-4B default", "Qwen2.5-3B default"])
        res.append(r)
    return res


def load_pair(d, tag):
    """Calls of each stream as arrays of type ids, from {d}/q1_types{tag}.jsonl."""
    calls = {}
    for line in open(f"{d}/q1_types{tag}.jsonl"):
        r = json.loads(line)
        if r["valid"] and r["type_id"] >= 0:
            calls.setdefault(r["stream"], {}).setdefault(r["call_index"], set()).add(r["type_id"])
    T = 1 + max(t for s in calls.values() for c in s.values() for t in c)
    return T, {s: [np.array(sorted(c)) for _, c in sorted(v.items())] for s, v in calls.items()}


# 20-ideas-per-call pairs: data dir, the two streams, pair name, model descriptions
PAIRS20 = {"gpt": ("data/gpt_pair", "G1", "K1", "gpt-6.2-sol vs gpt-5.4",
                   ["gpt-6.2-sol (effort high)", "gpt-5.4 (effort none, T = 1)"]),
           "claude": ("data/claude_pair", "G1", "C1", "gpt-6.2-sol vs claude-opus-5.5",
                      ["gpt-6.2-sol (effort high)", "claude-opus-5-5 (effort high)"])}


def pairs20(kind):
    d, sa, sb, name, models = PAIRS20[kind]
    res = []
    for tag in TAGS:
        if not Path(f"{d}/q1_types{tag}.jsonl").exists():
            continue
        T, P = load_pair(d, tag)
        r = run_pair(f"{name}, Q1, {tag[1:]}", P[sa], P[sb], T, (10, 20, 40, 80, 160))
        r.update(mapping=tag, models=models)
        res.append(r)
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["qwen", "gpt", "claude"]
    for w in which:
        res = qwen_pairs() if w == "qwen" else pairs20(w)
        json.dump(res, open(f"data/overlap_check_{w}.json", "w"), indent=1)
