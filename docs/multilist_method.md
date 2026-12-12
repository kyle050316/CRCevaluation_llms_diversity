# Multiple-list capture–recapture for idea counts

This note gives the estimator used in `scripts/diagnose_multilist.py`. It combines the K-list identification of
Dulce Rubio & Kennedy (2024, arXiv 2407.03539) with the two-list estimator used so far (Das, Kennedy & Jewell,
JASA 2024). The two-list estimator is the special case K = 2.

## 1. Setting

**Population and calls.**
- Population: idea types i = 1, …, N. Type i has per-call probability p_i under one generation mechanism (one pool).
- A budget of B calls is split at random into K lists of m = B/K calls each. All calls are independent and use the
  same prompt, so the lists are exchangeable.

**Captures.**
- Y_ik = 1 if type i appears in list k.
- Given p_i, the indicators Y_i1, …, Y_iK are i.i.d. Bernoulli(a_i), where a_i = 1 − (1 − p_i)^m.
- R_i = Σ_k Y_ik is the number of lists that caught type i.
- f_r = #{i : R_i = r}, and n = Σ_{r≥1} f_r is the number of observed types.

**Covariates.**
- X_i is computed from one randomly chosen observed item of type i: the core-sentence log-probability and the mode
  similarity.
- X never uses counts. Because the lists are exchangeable, the distribution of a single random item does not depend
  on how many times the type was caught. A log-mean-exp over all of a type's items would depend on it; see
  `REPORT_list_design.md` section 4.1.

**Distribution among observed types.**
- Q is the distribution among observed types.
- q_y(x) = Q(Y = y | X = x) for a capture history y ≠ 0.
- q_(r)(x) = Q(R = r | X = x).

**Targets.**
- The population size N.
- The expected number of distinct types in B0 calls: D(B0) = Σ_i [1 − (1 − p_i)^B0].

## 2. Identification (Dulce Rubio & Kennedy 2024)

**Assumption A_J.** Choose a set S of J lists. Given X, and among types missed by every list outside S, the capture
indicators of the lists in S have no highest-order interaction.

For J = 2 this reads: Y_j ⊥ Y_k | X, Y_l = 0 for all l ∉ {j, k}.

This is weaker than independence of all lists given X. It concerns only the types the other lists missed, and those
are the rare types, where the unseen ones are.

**Identification.** Under A_J, the odds of being unobserved are

    O(x) = P(Y = 0 | x) / P(Y ≠ 0 | x) = exp( Σ_{y ∈ {0,1}^S, y ≠ 0} (−1)^{|y|+1} log q_{(y, 0)}(x) ),

where (y, 0) is the history that equals y on S and 0 elsewhere. Then E[Σ_{observed} (1 + O(X_i))] = N.

**Plug-in estimator.** N̂ = Σ_{observed i} [1 + Ô(X_i)]. This has the same form as the two-list IPW estimator:
each observed type gets weight 1/γ̂(X_i), with γ = P(observed | X) = 1/(1 + O).

**The two-list case.** With K = 2 and J = 2, O = q10 q01 / q11, so 1 + O = q1 q2 / q12. This is exactly the current
estimator, Σ 1/π̂ with π̂ = q12 / (q1 q2).

## 3. Exchangeable lists: the estimator

**Pooling over lists.** The lists are exchangeable given the type, so q_y(x) = q_(|y|)(x) / C(K, |y|). Pooling over
all choices of S gives

    log O_J(x) = Σ_{r=1}^{J} (−1)^{r+1} C(J, r) [ log q_(r)(x) − log C(K, r) ].

The two cases used here:

    J = 2:  O_2 = ((K − 1) / (2K)) · q_(1)² / q_(2)
    J = 3:  O_3 = O_2 · Φ,   Φ = (q_(1)/K) (q_(3)/C(K,3)) / (q_(2)/C(K,2))²

**Algorithm (per sub-run).**
1. Split the B calls into K lists of m calls, and compute R_i for every observed type.
2. Fit a multinomial logistic model for Q(R = r | X), with classes 1, …, J and "more than J". Without X, use
   q_(r) = f_r / n.
3. Compute N̂_J = Σ_obs [1 + Ô_J(X_i)].
4. Extrapolate to D(tB) with the bounded IPW weight w_t(γ) = [1 − (1 − γ)^t] / γ ≤ t:

       D̂(tB) = Σ_obs w_t(γ̂_i),   γ̂_i = 1 / (1 + Ô_J(X_i)).

   At t = 1 this is the observed count; as t → ∞ it tends to N̂.
5. Sensitivity (Dulce Rubio & Kennedy, Section 5): N̂(δ) = Σ_obs [1 + Ô_2(X_i) e^δ], where δ is the log odds ratio
   of two lists among the types missed by the rest. J = 3 is the case δ = log Φ: it carries over the dependence
   seen among types caught by exactly one other list.

**Without X**, the estimator reduces to known forms:

    N̂_2 = n + ((K − 1)/K) · f1² / (2 f2)                              (Chao 1987, K occasions)
    K = 2:  N̂_2 = n + f1² / (4 f2) = n + n10 n01 / n11 under symmetry  (Lincoln–Petersen)
    K = B (one call per list): f_r are abundance counts; N̂_2 is Chao1
    N̂_3 = n + f1³ f3 C(K,2)³ / (K³ C(K,3) f2³)

## 4. What heterogeneity does

**Bias without X.** With E[f_r] = N C(K, r) E[a^r (1 − a)^(K−r)], the J = 2 estimator without X targets

    N E[a (1−a)^(K−1)]² / E[a² (1−a)^(K−2)]  ≤  N E[(1−a)^K] = E[f0]

by Cauchy–Schwarz. So under heterogeneity it is a lower bound. It is exact when a is constant over the types, with
each type weighted by (1 − a)^(K−2).

**The δ that would make it exact** is

    α = log( E[(1−a)^K] E[a² (1−a)^(K−2)] / E[a (1−a)^(K−1)]² ) ≥ 0.

This is the two-list overlap ratio restricted to the types missed by the other lists.

**Why more lists help.** The weight (1 − a)^(K−2) ≈ exp(−B p) removes types with p ≫ 1/B, the head that dominates
the two-list overlap. More lists cannot remove the heterogeneity among types with p ≲ 1/B.

**With X**, the same holds within each X cell, and X lowers the heterogeneity inside a cell.

## 5. Evaluation world

**Sub-runs.** As in `diagnose_mech.py`: B calls are drawn independently, with replacement, from one pool. The same
B calls are split into K = 2, 4, 10, 20 and B lists, so every K sees identical data.

**Truth.**
- N_ref is the number of types the pool contains.
- D(tB) = Σ_ref [1 − (1 − p_i)^(tB)], with p_i the pool frequency.

**Estimators.**
- Chapman (K = 2).
- S-DRK with J = 2 and J = 3, each with and without X.
- Chao bias-corrected: n + ((K−1)/K) f1 (f1 − 1) / (2 (f2 + 1)).
- First-order jackknife: n + ((K−1)/K) f1.
- KnowSum (smoothed Good–Toulmin, t = 10, k = 8, on all B calls).

**Checks.**
- IPW with the true π = 1 − (1 − p)^B, as a check on the world.
- The expected-count version of the J = 2 and J = 3 estimators without X, which shows their bias without sampling
  noise.
- The needed δ (α above), compared with the observable proxy log Φ.

## References

- Das, M., Kennedy, E. H., Jewell, N. P. Doubly robust capture-recapture methods for estimating population size.
  JASA 119 (2024). arXiv 2104.14091.
- Dulce Rubio, M., Kennedy, E. H. Population size estimation with many lists and heterogeneity: a conditional
  log-linear model among the unobserved. arXiv 2407.03539 (2024).
- Chao, A. Estimating the population size for capture-recapture data with unequal catchability. Biometrics 43
  (1987).
