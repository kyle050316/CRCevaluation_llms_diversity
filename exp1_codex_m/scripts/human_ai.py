"""Human + AI capture-recapture with AI prediction errors (the user's two-assumption formulation).

Data: A = AI found the individual, H = human found it. f (AI score) is seen only when A = 1; the true attribute Y
only when H = 1.  Assumption 1: A independent of H given Y.  Assumption 2: Y independent of H given (f, A = 1).

Estimator (discrete f bins, optional discrete strata W for the "condition on shared covariates" extension):
    a(y)    = n11(y) / nH(y)                      AI capture rate per true Y, read off the human list
    r_y(s)  = share of Y = y among 11 items in f-bin s, applied to every AI item in bin s (fills in 10)
    N_y     = sum_s nA(s) r_y(s) / a(y)            population count with Y = y
With in-sample cell means this equals the cross-fitted influence-function estimator sum Z_g in the user's note
(both correction terms sum to zero cell by cell), so it is the same estimator without sample splitting.
"""
import numpy as np


def estimate(A, H, Y, fbin, W=None, levels=(0, 1)):
    """A, H: 0/1 arrays over visible + invisible rows (invisible rows have A = H = 0 and are ignored).
    Y is used only where H = 1, fbin only where A = 1.  Returns dict of N_y and mu = N_1 / sum_y N_y."""
    A, H = np.asarray(A, int), np.asarray(H, int)
    W = np.zeros(len(A), int) if W is None else np.asarray(W)
    N = {y: 0.0 for y in levels}
    ok = True
    for w in np.unique(W[(A + H) > 0]):
        s_ = W == w
        a = {}
        for y in levels:
            hy = s_ & (H == 1) & (Y == y)
            a[y] = (A[hy].sum() / hy.sum()) if hy.sum() else np.nan
        nA_y = {y: 0.0 for y in levels}
        for b in np.unique(fbin[s_ & (A == 1)]):
            cell = s_ & (A == 1) & (fbin == b)
            c11 = cell & (H == 1)
            if c11.sum() == 0:            # overlap fails in this cell
                ok = False
                continue
            for y in levels:
                nA_y[y] += cell.sum() * (Y[c11] == y).mean()
        for y in levels:
            if nA_y[y] > 0:
                if not (a[y] > 0):
                    ok = False
                    continue
                N[y] += nA_y[y] / a[y]
    tot = sum(N.values())
    return dict(N={y: N[y] for y in levels}, mu=(N[1] / tot if tot else np.nan), overlap_ok=ok)


def lincoln_petersen(A, H):
    n11 = int(((A == 1) & (H == 1)).sum())
    return (A.sum() + 1) * (H.sum() + 1) / (n11 + 1) - 1


def odds_ratio(A, H, mask):
    t = lambda a, h: ((A == a) & (H == h) & mask).sum() + 0.5  # noqa: E731
    return t(1, 1) * t(0, 0) / (t(1, 0) * t(0, 1))
