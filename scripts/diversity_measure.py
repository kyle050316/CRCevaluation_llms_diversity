"""Diversity of each probe config at an equal number of ideas (CPU only; bge-m3 on CPU).

Ideas = numbered items of each call (first b kept). Core text = the bold title if present, else the
text up to the first ':', dash or sentence end. All configs' cores are embedded and clustered together
(average linkage, cosine distance thresholds), so "distinct ideas" counts are on one shared scale.
Metrics per config (n = --n ideas, taken from the first calls): distinct clusters at each threshold,
Vendi score (exp of the entropy of the eigenvalues of the cosine-similarity matrix / n; threshold-free),
format validity (share of calls with exactly b items). Uncertainty: 200 random half-samples of the
calls (without replacement; with replacement would repeat calls and bias distinct counts down), i.e.
the metric at n/2 ideas: mean and 5-95% range.
Baselines without new spend: gpt-5.4 none T1 b10 and b1 from data/gpt54.
"""
import argparse, json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "diversity_probe"
ITEM = re.compile(r"^\s*(?:\*\*)?(\d{1,2})[.)]\s+", re.M)
ap = argparse.ArgumentParser()
ap.add_argument("--q", default="q1")
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--thr", default="0.10,0.15,0.20,0.25")
ap.add_argument("--boot", type=int, default=200)
a = ap.parse_args()


def split(text, b):
    st = list(ITEM.finditer(text or ""))
    parts = [text[m.start():(st[k + 1].start() if k + 1 < len(st) else len(text))].strip() for k, m in enumerate(st)]
    return parts[:b], len(parts)


def core(item):
    t = ITEM.sub("", item, count=1).strip()
    m = re.match(r"\*\*(.+?)\*\*", t)
    if m:
        c = m.group(1)
    else:
        c = re.split(r":|—| - |\.\s|\n", t, maxsplit=1)[0]
    c = re.sub(r"[*_`#]", "", c).strip(" :.-—")
    return c[:200] if c else t[:120]


configs = {}
for f in sorted(P.glob(f"{a.q}_*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    rows = sorted([r for r in rows if "error" not in r], key=lambda r: r["call_index"])
    if rows:
        configs[rows[0]["name"]] = [(r["text"], r["b"]) for r in rows]
if True:
    base = {"q1": ((10, "q1_b10_r1_calls.jsonl"), (1, "q1_b1_r1_calls.jsonl")), "q2": ((1, "q2_b1_r1_calls.jsonl"),)}
    for b, fn in base[a.q]:
        rows = [json.loads(l) for l in open(ROOT / "data" / "gpt54" / fn)]
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(rows))[: a.n // b]
        configs[f"{'q2_' if a.q == 'q2' else ''}g54_none_T1_b{b}(existing)"] = [(rows[k]["raw_text"], b) for k in pick]

ideas, owner, callid, valid = [], [], [], {}
for name, calls in configs.items():
    n_ok, cnt = 0, 0
    for ci, (text, b) in enumerate(calls):
        if cnt >= a.n:
            break
        parts, n_found = split(text, b) if b > 1 else ([text.strip()], 1)
        n_ok += (n_found == b)
        for it in parts:
            if cnt >= a.n:
                break
            ideas.append(core(it)); owner.append(name); callid.append(ci); cnt += 1
    valid[name] = (n_ok / max(1, min(len(calls), -(-a.n // b))), cnt)
owner, callid = np.array(owner), np.array(callid)
print(f"{len(ideas)} ideas from {len(configs)} configs; embedding on CPU ...", flush=True)

from sentence_transformers import SentenceTransformer
E = SentenceTransformer("BAAI/bge-m3", device="cpu").encode(ideas, batch_size=64, normalize_embeddings=True,
                                                           show_progress_bar=False).astype(np.float32)
np.save(P / f"{a.q}_cores_emb.npy", E)
json.dump({"ideas": ideas, "owner": owner.tolist(), "call": callid.tolist()}, open(P / f"{a.q}_cores.json", "w"))
from sklearn.cluster import AgglomerativeClustering
labels = {}
for d in map(float, a.thr.split(",")):
    labels[d] = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                        distance_threshold=d).fit_predict(E)


def vendi(X):
    K = X @ X.T / len(X)
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    w = w[w > 1e-12] / w.sum()
    return float(np.exp(-(w * np.log(w)).sum()))


rng = np.random.default_rng(1)
res = []
for name in configs:
    m = owner == name
    calls = np.unique(callid[m])
    r = {"name": name, "n_ideas": int(m.sum()), "format_ok": round(valid[name][0], 2)}
    for d, lab in labels.items():
        r[f"clusters_{d}"] = int(len(np.unique(lab[m])))
    r["vendi"] = vendi(E[m])
    bs = {"c15": [], "vendi": []}
    for _ in range(a.boot):
        pick = rng.choice(calls, len(calls) // 2, replace=False)
        idx = np.where(m & np.isin(callid, pick))[0]
        bs["c15"].append(len(np.unique(labels[0.15][idx])))
        bs["vendi"].append(vendi(E[idx]))
    r["half_n"] = int(np.mean([0]) + m.sum() // 2)
    r["half_clusters_0.15"] = [float(np.mean(bs["c15"]))] + [float(np.quantile(bs["c15"], q)) for q in (.05, .95)]
    r["half_vendi"] = [float(np.mean(bs["vendi"]))] + [float(np.quantile(bs["vendi"], q)) for q in (.05, .95)]
    res.append(r)
res.sort(key=lambda r: -r["clusters_0.15"])
json.dump(res, open(P / f"{a.q}_diversity.json", "w"), indent=1)
thr = list(labels)
print(f"{'config':30s} {'ideas':>5s} {'fmt':>4s} " + " ".join(f"c@{d:.2f}" for d in thr) +
      "  Vendi | half-samples: c@0.15 mean [5-95%]  Vendi mean [5-95%]")
for r in res:
    print(f"{r['name']:30s} {r['n_ideas']:5d} {r['format_ok']:4.2f} " + " ".join(f"{r[f'clusters_{d}']:6d}" for d in thr)
          + f"  {r['vendi']:5.1f} |  {r['half_clusters_0.15'][0]:5.1f} [{r['half_clusters_0.15'][1]:3.0f},"
          f"{r['half_clusters_0.15'][2]:3.0f}]   {r['half_vendi'][0]:5.1f} [{r['half_vendi'][1]:4.1f},{r['half_vendi'][2]:4.1f}]")
