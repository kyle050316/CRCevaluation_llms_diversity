"""Preview, no new spend: do early and late positions of a 10-idea call behave like lists with
different mechanisms? Data: existing gpt-5.4 Q1 10/call run (160 calls, 1,600 ideas).
Bootstrap world = these 160 calls; calls are resampled with replacement, lists use disjoint draws.
  iid design      : list A, B = all 10 items of n calls each
  position design : list A = items 1-5 of n calls, list B = items 6-10 of n other calls
Truth = types in the 1,600-idea pool. Chapman (no Z) / truth, plus the across-type correlation of
early and late counts. Also: penalty check for the perfect-Z cloglog fit on the Qwen pool.
"""
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path.home() / "Downloads" / "idea_overlap_pilot"
ITEM = re.compile(r"^\s*(?:\*\*)?(\d{1,2})[.)]\s+", re.M)


def core(item):
    t = ITEM.sub("", item, count=1).strip()
    m = re.match(r"\*\*(.+?)\*\*", t)
    c = m.group(1) if m else re.split(r":|—| - |\.\s|\n", t, maxsplit=1)[0]
    c = re.sub(r"[*_`#]", "", c).strip(" :.-—")
    return c[:200] if c else t[:120]


rows = [json.loads(l) for l in open(ROOT / "data" / "gpt54" / "q1_b10_r1_calls.jsonl")]
calls = []
for r in rows:
    txt = r.get("raw_text") or ""
    st = list(ITEM.finditer(txt))
    parts = [txt[m.start():(st[k + 1].start() if k + 1 < len(st) else len(txt))] for k, m in enumerate(st)]
    if len(parts) >= 10:
        calls.append([core(p) for p in parts[:10]])
print(f"{len(calls)} calls with 10 items")
texts = [c for cl in calls for c in cl]
from sentence_transformers import SentenceTransformer
E = SentenceTransformer("BAAI/bge-m3", device="cpu").encode(texts, batch_size=64, normalize_embeddings=True,
                                                           show_progress_bar=False)
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import spearmanr
rng = np.random.default_rng(0)
C = len(calls)
for thr in (0.10, 0.15):
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=thr).fit_predict(E).reshape(C, 10)
    T = lab.max() + 1
    early = np.bincount(lab[:, :5].ravel(), minlength=T); late = np.bincount(lab[:, 5:].ravel(), minlength=T)
    sp = spearmanr(early, late).statistic
    pe = np.corrcoef(np.log1p(early), np.log1p(late))[0, 1]
    print(f"\nthr {thr}: {T} types; early-only {(late == 0).sum()}, late-only {(early == 0).sum()}, both "
          f"{((early > 0) & (late > 0)).sum()}; corr(log1p early, log1p late) {pe:.2f}, Spearman {sp:.2f}")
    top = np.argsort(-(early + late))[:5]
    print("  top types (early, late):", [(int(early[t]), int(late[t])) for t in top])
    for n in (10, 20, 40, 80):
        res = {"iid": [], "position": [], "iid_equal_items": []}
        for _ in range(400):
            a, b = rng.integers(C, size=n), rng.integers(C, size=n)
            for name, (LA, LB) in {"iid": (lab[a], lab[b]), "position": (lab[a, :5], lab[b, 5:]),
                                   "iid_equal_items": (lab[a[:n // 2]], lab[b[:n // 2]])}.items():
                A = np.zeros(T, bool); B = np.zeros(T, bool); A[LA.ravel()] = True; B[LB.ravel()] = True
                n1, n2, m = A.sum(), B.sum(), (A & B).sum()
                res[name].append(((n1 + 1) * (n2 + 1) / (m + 1) - 1) / T)
        print(f"  n = {n:3d} calls per list: Chapman / truth  iid {np.median(res['iid']):.2f}   "
              f"iid, same items as position {np.median(res['iid_equal_items']):.2f}   "
              f"position {np.median(res['position']):.2f}")

# penalty check: perfect Z (log K), cloglog, independent calls, Qwen pool
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(ROOT / "scripts"))
from scipy.optimize import minimize
from diagnose_big import load, labels
D = str(ROOT / "data" / "qwen_big")


def fit(X, y, pen):
    X = (X - X.mean(0)) / X.std(0)
    def parts(th):
        eA = np.clip(th[0] + X @ th[2:], -30, 6); eB = np.clip(th[1] + X @ th[2:], -30, 6)
        lA = np.log(-np.expm1(-np.exp(eA))); lB = np.log(-np.expm1(-np.exp(eB)))
        mA, mB = -np.exp(eA), -np.exp(eB)
        return lA, lB, mA, mB, np.log(-np.expm1(np.minimum(mA + mB, -1e-12)))
    def nll(th):
        lA, lB, mA, mB, lobs = parts(th)
        return -(np.where(y == 2, lA + lB, np.where(y == 0, lA + mB, mA + lB)) - lobs).sum() + pen * (th[2:] ** 2).sum()
    r = minimize(nll, np.zeros(X.shape[1] + 2), method="L-BFGS-B")
    return float(np.exp(-parts(r.x)[4]).sum()), float(r.x[2])


print("\nPerfect Z (log K), cloglog, independent calls: median [mean] of estimate / N_ref; median slope")
for q, tag in (("q1", "_thr12"), ("q2", "_thr12")):
    d = load(D, q, tag); T, M, ty = d["T"], d["M"], d["ty"]
    K = np.bincount(ty, minlength=T); N = (K > 0).sum(); Z = np.log(np.maximum(K, 1))[:, None].astype(float)
    item_of_call = np.full(M, -1); item_of_call[d["call_of"]] = np.arange(len(d["call_of"]))
    for B in (200, 800):
        out = {0.0: [], 0.5: [], 5.0: []}; sl = {k: [] for k in out}
        for _ in range(40):
            ia, ib = item_of_call[rng.integers(M, size=B // 2)], item_of_call[rng.integers(M, size=B // 2)]
            RA = np.zeros(T, int); RB = np.zeros(T, int); RA[ty[ia[ia >= 0]]] = 1; RB[ty[ib[ib >= 0]]] = 1
            O = (RA + RB) > 0; y = labels(RA, RB, O)
            if len(np.unique(y)) < 3:
                continue
            for pen in out:
                v, s = fit(Z[O], y, pen); out[pen].append(v / N); sl[pen].append(s / Z[O].std())
        print(f"  {q}{tag} B={B}: " + "  ".join(f"penalty {p:g}: {np.median(v):.2f} [{np.mean(v):.2f}] slope {np.median(sl[p]):.2f}"
                                            for p, v in out.items()) + "   (true slope 1)")
