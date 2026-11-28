"""GPT (20 ideas per call) two-list designs.
  prep     data/gpt_mech/q1_{mech}.jsonl -> calls file in the pilot format (stream G1 = default, H1 = dom,
           J1 = per), so prep_items / semantic.py canon_items / embed / threshold_types run unchanged
  analyze  bootstrap world: each list = n calls drawn with replacement from its own pool; a list catches
           every type among its calls' 20 items. Designs: iid (default, default), dom (default, dom),
           per (default, per), dom_dom (dom, dom). Truth = types reachable from either pool. Estimates: obs, Chapman, true_pi
           (P(type in a call) = share of the pool's calls containing it), and IPW with Z = mean list
           position of the type's observed items (early items are the common ones; no counts used).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "gpt_mech"
STREAM = {"default": "G1", "dom": "H1", "per": "J1"}
DESIGNS = {"iid": ("default", "default"), "dom": ("default", "dom"), "per": ("default", "per"),
           "dom_dom": ("dom", "dom")}


def prep(mechs):
    for m in mechs:
        rows = [json.loads(l) for l in open(D / f"q1_{m}.jsonl")]
        rows = sorted({r["call_index"]: r for r in rows if "error" not in r}.values(), key=lambda r: r["call_index"])
        with open(D / f"q1_{m}_calls.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"stream": STREAM[m], "call_index": r["call_index"], "batch_size": 20,
                                    "raw_text": r["raw_text"], "condition": r["condition"],
                                    "truncated": r.get("status") != "completed"}) + "\n")
        print(m, len(rows), "calls")


def analyze(tag, budgets, reps):
    sys.path.insert(0, str(ROOT / "scripts"))
    from diagnose_big import labels, fit_ipw
    items = [json.loads(l) for l in open(D / "q1_items.jsonl")]
    rows = [json.loads(l) for l in open(D / f"q1_types{tag}.jsonl")]
    T = 1 + max(r["type_id"] for r in rows if r["type_id"] is not None)
    calls = {}                                          # (stream, call_index) -> [(type, position)]
    for it, r in zip(items, rows):
        if r["valid"] and r["type_id"] is not None:
            calls.setdefault((it["stream"], it["call_index"]), []).append((r["type_id"], it["item_position"]))
    pools = {m: [calls[c] for c in sorted(calls) if c[0] == s] for m, s in STREAM.items()}
    pools = {m: v for m, v in pools.items() if v}
    theta = {m: np.bincount([t for c in v for t in {x[0] for x in c}], minlength=T) / len(v) for m, v in pools.items()}
    rng = np.random.default_rng(0)
    out = []
    for g, (pa, pb) in DESIGNS.items():
        if pa not in pools or pb not in pools:
            continue
        U = (theta[pa] + theta[pb]) > 0; N = int(U.sum())
        KA, KB = theta[pa][U], theta[pb][U]
        dep = {"design": g, "N_union": N, "only_A": int(((KA > 0) & (KB == 0)).sum()),
               "only_B": int(((KA == 0) & (KB > 0)).sum()),
               "corr_log": float(np.corrcoef(np.log1p(KA * 100), np.log1p(KB * 100))[0, 1]) if pa != pb else 1.0,
               "rho_LP": float(N * (KA * KB).sum() / (KA.sum() * KB.sum()))}
        for n in budgets:                               # n calls per list
            est = {k: [] for k in ("obs", "chapman", "true_pi", "ipw_position")}
            pi = 1 - (1 - theta[pa]) ** n * (1 - theta[pb]) ** n
            iA, iB = 1 - (1 - KA) ** n, 1 - (1 - KB) ** n      # inclusion prob. per list at this budget
            rho_n = float(N * (iA * iB).sum() / (iA.sum() * iB.sum()))
            for _ in range(reps):
                A = [pools[pa][k] for k in rng.integers(len(pools[pa]), size=n)]
                Bl = [pools[pb][k] for k in rng.integers(len(pools[pb]), size=n)]
                RA = np.zeros(T, int); RB = np.zeros(T, int)
                pos_sum = np.zeros(T); pos_n = np.zeros(T)
                for L, R in ((A, RA), (Bl, RB)):
                    for c in L:
                        for t, p in c:
                            R[t] = 1; pos_sum[t] += p; pos_n[t] += 1
                O = (RA + RB) > 0; y = labels(RA, RB, O)
                est["obs"].append(O.sum() / N)
                est["chapman"].append(((RA.sum() + 1) * (RB.sum() + 1) / ((RA * RB).sum() + 1) - 1) / N)
                est["true_pi"].append((1 / pi[O]).sum() / N)
                v = fit_ipw((pos_sum[O] / pos_n[O])[:, None], y)
                if v is not None:
                    est["ipw_position"].append(v / N)
            out.append({**dep, "n_calls_per_list": n, "rho_budget": rho_n, **{k: float(np.median(v)) for k, v in est.items() if v},
                        **{k + "_mean": float(np.mean(v)) for k, v in est.items() if v}})
            print(f"{tag} {g:4s} n={n:3d} calls/list N={N} " + " ".join(
                f"{k}={np.median(v):.2f}" for k, v in est.items() if v) + f"  (corr {dep['corr_log']:.2f}, rho_LP {dep['rho_LP']:.2f}, at this budget {rho_n:.2f})")
    json.dump(out, open(D / f"analysis{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "analyze"])
    ap.add_argument("--mechs", default="default,dom")
    ap.add_argument("--tags", default="_thr12,_thr08")
    ap.add_argument("--budgets", default="5,10,20,40,80")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.mechs.split(","))
    else:
        for t in a.tags.split(","):
            analyze(t, list(map(int, a.budgets.split(","))), a.reps)
