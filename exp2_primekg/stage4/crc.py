"""Two-list capture-recapture with a fitted capture model (the recipe kept after Experiments 1 and 2).

A true pair is on list 1 only (pattern 0), on list 2 only (1), on both (2) or on neither (-1, never observed).
q(Z) = P(pattern | Z, the pair is on at least one list) is ONE multinomial logit in the features Z, fitted on the
captured pairs only. If the lists capture independently given Z, a pair is captured with probability
    pi(Z) = q11 / ((q10 + q11) (q01 + q11)),   so a captured pair stands for 1 / pi(Z) = 1 + q10 q01 / q11 true pairs.
N = sum of the weights; the number of correct predictions of a model = sum of the weights of its captured hits.

What is in the recipe, and why:
  cross-fitting   q for a drug's pairs comes from a model fitted without that drug (two folds of drugs, repeated)
  recalibration   the fitted probabilities are shifted (two numbers per list) until the weights balance: among the pairs
                  on list 2, the weights 1 / P(list 1 | list 2, Z) of those also on list 1 add up to the number of
                  pairs on list 2, and the same with the lists exchanged. Without it the estimate of N moves by 20
                  points with the regularisation strength while the log loss hardly changes.
  per-model refit if the captured hits of an evaluated model are not spread over the three patterns as q predicts
                  (chi-square test, p < 0.01), q is fitted again with the model's hit indicator and hit x MeSH category.
                  The indicator is the model's own output, so no outside information enters.
  weight cap      pi is bounded below by 0.05 (weights at most 20).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chisquare
from sklearn.linear_model import LogisticRegression

C = 0.5          # inverse L2 penalty of the multinomial logit
FLOOR = 0.05     # lower bound of pi
ALPHA = 0.01     # level of the balance test that triggers the per-model refit
MIN_HITS = 30    # a model needs this many captured hits to be refitted


def folds(clusters, visible, n_rep, seed):
    """Two folds by cluster (drug), repeated. A cluster with no captured pair is predicted by both halves (weight 1/2)."""
    elig = np.unique(clusters[visible]); missing = ~np.isin(clusters, elig)
    rng = np.random.default_rng(seed)
    for r in range(n_rep):
        left = np.isin(clusters, rng.permutation(elig)[: len(elig) // 2])
        for mask in (left, ~left):
            test = mask | missing
            yield r, visible & ~mask, test, np.where(missing[test], .5, 1.)


def standardize(X, train):
    """Continuous columns get mean 0 and sd 1 from the training rows; 0/1 columns stay as they are."""
    X = X.astype(float).copy()
    cont = np.array([len(np.unique(X[:, j])) > 2 for j in range(X.shape[1])])
    mu, sd = X[train][:, cont].mean(0), X[train][:, cont].std(0) + 1e-9
    X[:, cont] = (X[:, cont] - mu) / sd
    return X


def crossfit(X, c, clusters, n_rep=5, seed=0, extra=None):
    """Out-of-fold pattern probabilities (columns 10, 01, 11) for every row, averaged over the repeats.
    extra: columns appended after standardisation (the hit indicator of the per-model refit)."""
    v = c >= 0; S = np.zeros((n_rep, len(c), 3))
    for i, (r, tr, te, w) in enumerate(folds(clusters, v, n_rep, seed)):
        Z = standardize(X, tr)
        if extra is not None:
            Z = np.column_stack([Z, extra])
        m = LogisticRegression(C=C, max_iter=5000).fit(Z[tr], c[tr])
        out = np.zeros((int(te.sum()), 3)); out[:, m.classes_] = m.predict_proba(Z[te])
        S[r][te] += out * w[:, None]
    return S.mean(0)


def implied_p(q):
    q = np.maximum(q, 1e-9)
    return q[:, 2] / (q[:, 1] + q[:, 2]), q[:, 2] / (q[:, 0] + q[:, 2])   # P(list 1 | list 2), P(list 2 | list 1)


def p_to_q(p1, p2):
    pi = p1 + p2 - p1 * p2
    return np.column_stack([p1 * (1 - p2), (1 - p1) * p2, p1 * p2]) / pi[:, None]


def recalibrate(q, c):
    """logit p -> a + b logit p for each list, with (a, b) chosen so that the weights balance exactly, overall and
    along the fitted logit (the calibration loss of Tan 2020 applied to the fitted logit)."""
    p1, p2 = implied_p(q); out = []
    for p, on in ((p1, c >= 1), (p2, (c == 0) | (c == 2))):
        p = np.clip(p, 1e-6, 1 - 1e-6); l = np.log(p / (1 - p)); y = (c[on] == 2).astype(float); lo = l[on]

        def f(th):
            z = np.clip(th[0] + th[1] * lo, -30, 30); e = np.exp(-z); g = -y * e + (1 - y)
            return (y * e + (1 - y) * z).sum(), np.array([g.sum(), (g * lo).sum()])
        r = minimize(f, np.array([0.0, 1.0]), jac=True, method="BFGS")
        out.append(1 / (1 + np.exp(-np.clip(r.x[0] + r.x[1] * l, -30, 30))))
    return p_to_q(np.clip(out[0], 1e-4, 1 - 1e-4), np.clip(out[1], 1e-4, 1 - 1e-4))


def pi_of(q, floor=FLOOR):
    q = np.maximum(q, 1e-12)
    return np.clip(q[:, 2] / ((q[:, 0] + q[:, 2]) * (q[:, 1] + q[:, 2])), floor, 1.0)


def balance_p(q, c, hit):
    """p-value of 'the captured hits of the model are spread over the three patterns as q predicts' (needs no truth)"""
    h = hit & (c >= 0)
    if not h.any():
        return np.nan
    obs = np.bincount(c[h], minlength=3).astype(float); ex = q[h].sum(0); ok = ex > 0
    return float(chisquare(obs[ok], ex[ok] * obs[ok].sum() / ex[ok].sum()).pvalue)


def estimate(X, c, clusters, hits, cats, n_rep=5, seed=0):
    """X: features (rows = pairs); c: pattern; clusters: drug of each row; hits: {model: boolean array};
    cats: 0/1 MeSH category columns used in the per-model refit.
    Returns pi (shared capture probability of every row) and, for each model, the pi used for it and whether it was refitted.
    Weights are (c >= 0) / pi."""
    q = crossfit(X, c, clusters, n_rep, seed)
    pi = pi_of(recalibrate(q, c)); models = {}
    for g, h in hits.items():
        p = balance_p(q, c, h); refit = bool(p < ALPHA) and int((h & (c >= 0)).sum()) >= MIN_HITS; pig = pi
        if refit:
            hf = h.astype(float)
            pig = pi_of(recalibrate(crossfit(X, c, clusters, n_rep, seed, extra=np.column_stack([hf, hf[:, None] * cats])), c))
        models[g] = dict(p=p, refit=refit, pi=pig)
    return dict(pi=pi, models=models)
