"""Why RotatE builders are underestimated (validation only: uses T)."""
import sys, json
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + "/scripts")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import run_crc as R

T = R.truth()["T"]
A, B = R.load_set("BXold") & T, R.load_set("LR") & T
Tl = sorted(T)
inA = np.array([p in A for p in Tl]); inB = np.array([p in B for p in Tl]); obs = inA | inB
pat = np.where(inA & ~inB, 0, np.where(~inA & inB, 1, 2))
R.PROBES[:] = ["qwen7", "llama8"]
X, grp, names = R.featurize(Tl, False)
clf = LogisticRegression(C=0.5, max_iter=3000).fit(X[obs], pat[obs])
S = clf.predict_proba(X)
q1, q2, q12 = S[:, 0] + S[:, 2], S[:, 1] + S[:, 2], S[:, 2]
pi = np.clip(q12 / (q1 * q2), 0.05, 1)
pA, pB = q12 / q2, q12 / q1
print(f"all T: actual capture {obs.mean():.3f}; mean estimated pi over T {pi.mean():.3f}; implied by IPW (n_obs / sum 1/pi over obs) {obs.sum() / (1 / pi[obs]).sum():.3f}")
print(f"P(A): actual {inA.mean():.3f} est {pA.mean():.3f};  P(B): actual {inB.mean():.3f} est {pB.mean():.3f}")
print("\ncalibration of estimated pi on T")
bins = [0, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01]
cut = pd.cut(pi, bins, right=False)
print(pd.DataFrame({"pi": pi, "obs": obs}).groupby(cut, observed=True).agg(n=("obs", "size"), est_pi=("pi", "mean"), actual=("obs", "mean")).round(3))
# conditional dependence: among T, P(B) when A captured vs missed, within pi bins
print("\nP(in B | in A) vs P(in B | not in A), within estimated-pi bins")
df = pd.DataFrame({"cut": cut, "A": inA, "B": inB})
print(df.groupby(["cut", "A"], observed=True).B.mean().unstack().round(3))
print("\nbuilders: actual capture of their true hits vs what IPW assumes")
held = set(json.load(open(ROOT + "/work/kge/heldout.json"))["heldout"])
isheld = np.array([p[0] in held for p in Tl])
print(f"  heldout-drug T: actual {obs[isheld].mean():.3f}, mean est pi {pi[isheld].mean():.3f}")
for b in ["Q14", "Q14W", "L8M", "KR5", "KR10", "KR25"]:
    M = R.load_set(b)
    h = np.array([p in M for p in Tl])
    est_tp = (1 / pi[h & obs]).sum()
    print(f"  {b:5s} true hits {h.sum():5d} | captured {obs[h].mean():.3f} | mean est pi over all its true hits {pi[h].mean():.3f} | "
          f"IPW TP {est_tp:7.1f} vs true {h.sum()} ({est_tp / h.sum() - 1:+.1%})")
# profile of RotatE true hits
M = R.load_set("KR25"); h = np.array([p in M for p in Tl])
drugA = {p[0] for p in A}; drugB = {p[0] for p in B}; disA = {p[1] for p in A}; disB = {p[1] for p in B}
pt = R.pubtator()
lit = np.array([pt.treat.get(p, 0) if p in pt.index else 0 for p in Tl], float)
first = np.array([pt.first_treat_pmid.get(p, np.nan) if p in pt.index else np.nan for p in Tl])
sq, sl = R.probe_scores("qwen7"), R.probe_scores("llama8")
prb = np.array([(sq[p] + sl[p]) / 2 for p in Tl])
def prof(mask, lab):
    ii = np.where(mask)[0]
    dA = np.mean([Tl[i][0] not in drugA for i in ii]); dB = np.mean([Tl[i][0] not in drugB for i in ii])
    print(f"  {lab:34s} n {len(ii):4d} | drug has no A edge {dA:.2f} | drug has no B edge {dB:.2f} | "
          f"any PubTator treat paper {np.mean(lit[ii] > 0):.2f} | first treat paper after 2004 {np.mean(first[ii] >= 15e6):.2f} | "
          f"median probe {np.median(prb[ii]):+.1f} | mean est pi {pi[ii].mean():.2f}")
print("\nprofile (heldout drugs only)")
prof(isheld & obs, "heldout T, captured")
prof(isheld & ~obs, "heldout T, missed by both")
prof(h & obs, "RotatE-25 true hits, captured")
prof(h & ~obs, "RotatE-25 true hits, missed by both")
