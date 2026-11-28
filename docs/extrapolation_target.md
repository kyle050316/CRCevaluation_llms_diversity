# Extrapolation as a target parameter

This note writes "how many distinct ideas would B₀ calls give" as a target parameter, in the style of
*Transferable Model Evaluation*: the setup, an assumption, an identification result, and an estimator. It covers the
two-list case of the paper and the K-list case (Dulce Rubio & Kennedy 2024). The population size N is the limit
t → ∞. The derivations in Sections 4–5 are new; they are proof sketches to be checked.

## 1. Setup

**Types and calls.**
- Idea types are i = 1, …, N, each with features Z_i. N may be unknown, and may even be infinite.
- One call to the model produces a set S of types. Type i appears in a call with probability p_i.
- A budget of B independent calls is split into K lists of m = B/K calls each.

**Capture indicators.**
- R_ik = 1{type i appears in list k}, for k = 1, …, K.
- I_i = 1{Σ_k R_ik ≥ 1} is the indicator that type i is observed.
- We observe {(R_i, Z_i) : I_i = 1}.

**Distributions.** As in the paper:
- μ is the distribution of (R, Z) for a type drawn uniformly from the population;
- ν = μ(· | I = 1) is the distribution among observed types;
- all q-functions are defined under ν.

**Assumption 1 (as in the paper).** Given Z_i, the indicators R_i1, …, R_iK are i.i.d. Bernoulli(a(Z_i)), with
a(z) = 1 − (1 − p(z))^m. In words, how often a type is produced depends on the type only through Z.

The independence across lists holds by design, since lists are disjoint sets of independent calls. The substantive
part of the assumption is that p depends only on Z.

**Inclusion probability.** Under Assumption 1, π*(z) := μ(I = 1 | Z = z) = 1 − (1 − p(z))^B.

## 2. Target parameter (in expectation)

For t ≥ 1, the target is the expected number of distinct types in tB independent calls:

    θ_t := E | S_1 ∪ … ∪ S_{tB} | = Σ_{i=1}^{N} [1 − (1 − p_i)^{tB}] = E Σ_{i=1}^{N} h_t(π*(Z_i)),
    h_t(π) := 1 − (1 − π)^t.

The last equality uses (1 − p)^{tB} = (1 − π)^t, which follows from the independence of calls.

**Special cases.**
- θ_1 = E[n], the expected number of observed types.
- θ_∞ = E[N] = Σ_i 1, the paper's "True" target with h_TR = 1 (when N is finite).

**θ_t is always finite.** θ_t ≤ tB · E|S|, even when N is infinite. Fine-grained idea spaces may have no finite N,
but θ_t is still well defined.

**Ratio forms.** These parallel the paper's α and β:
- coverage at the current budget: E[n] / θ_t;
- discovery rate of new ideas: (θ_t − θ_1) / ((t − 1) B).

## 3. Nuisances

**Two lists (the paper).**

    q1 = Eν[R1 | Z],  q2 = Eν[R2 | Z],  q12 = Eν[R1 R2 | Z]
    π* = q12 / (q1 q2)
    η  = R1/q1 + R2/q2 − R1 R2 / q12 − 1

**K exchangeable lists (Dulce Rubio & Kennedy, pooled over pairs).** Let R = Σ_k R_k and q_(r) = ν(R = r | Z).

    O  = ((K − 1) / (2K)) · q_(1)² / q_(2)
    π* = 1 / (1 + O)
    η  = (1 − π*) · ( 2·1{R = 1} / q_(1) − 1{R = 2} / q_(2) − 1 )

**Two properties of the residual η**, both checked directly:
- Eν[η | Z] = 0;
- Eν[∂η | Z] = ∂ log π* for any perturbation of the q's.

At K = 2 with q10 = q01, the K-list η equals the two-list η.

## 4. Identification

Define the weight and its correction coefficient:

    w_t(π) := h_t(π) / π = Σ_{j=0}^{t−1} (1 − π)^j          (integer t; a polynomial of degree t − 1)
    c_t(π) := −π w_t'(π) = w_t(π) − t (1 − π)^{t−1}

**Proposition 1.** Under Assumption 1, with q12 > 0 (two lists) or q_(2) > 0 (K lists), and any t ≥ 1:

    θ_t = E Σ_{i : I_i = 1} w_t(π*(Z_i))                                        (IPW form)
        = E Σ_{i : I_i = 1} [ w_t(π*(Z_i)) + c_t(π*(Z_i)) · η_i ]              (augmented form)

*Proof sketch.*
- By the paper's Lemma 1, π* = μ(I = 1 | Z). So E Σ_{I=1} w_t(π*(Z)) = E Σ_i π*(Z_i) w_t(π*(Z_i)) = E Σ_i h_t(π*(Z_i)).
- The augmentation has mean zero because Eν[η | Z] = 0.

**The t → ∞ case is the paper's estimator.** There, w = 1/π and c = 1/π, so the summand is (1/π)(1 + η) =
(1/π)(R1/q1 + R2/q2 − R1R2/q12).

**Why c_t and not w_t.** One could plug h = h_t(π*) straight into the paper's Corollary 1. That gives w_t(π)(1 + η):
it is unbiased at the true nuisances, but not orthogonal, because h itself depends on π. The extra term
−t(1 − π)^{t−1} η in c_t is what removes the first-order sensitivity to π (Proposition 2).

## 5. Properties

**Proposition 2 (orthogonality).** The derivative of E Σ_{I=1} [w_t(π_q) + c(π_q) η_q] with respect to q, at the
true q, is w_t'(π) ∂π + c(π) ∂π / π. It vanishes exactly when c = −π w_t' = c_t. The bias of the augmented estimator
is therefore second order in the nuisance errors, which is the paper's "double robust" behaviour.

**Proposition 3 (bounded weights; no positivity on π).**
- For t ≥ 1 and π ∈ [0, 1]: 1 ≤ w_t(π) ≤ t and 0 ≤ c_t(π) ≤ t.
- Proof: 1 − (1 − π)^t = ∫_0^π t (1 − s)^{t−1} ds ≥ t π (1 − π)^{t−1}.
- So the influence function is bounded once the q's are bounded away from 0. Only list overlap (q12 ≥ ε, or
  q_(2) ≥ ε) is needed. The paper's condition π* ≥ ε is not.

**Size of the second-order remainder.** A Taylor expansion of the curvature term gives:
- for θ_t: about ½ t(t−1) · E[ π · (π̂/π − 1)² ], plus products of q errors;
- for N (t = ∞): about ½ E[ (π̂/π − 1)² / π ].

So a relative error in π is multiplied by π for θ_t, and divided by π for N. This is why weight explosions do not
occur for θ_t.

**Robustness when Assumption 1 fails.**
- If p varies within a Z cell, N has an unbounded (downward) bias: Section 4 of `multilist_method.md` shows the
  K-list estimator is then a lower bound.
- For t ≤ 2 the bias of θ_t is small. Under a Poisson approximation, θ_2 − θ_1 has an unbiased estimator that needs
  no assumption on the heterogeneity (Good–Toulmin: f1 − f2 + f3 − …).
- Empirically (`diagnose_multilist.py`), the 10-list IPW estimate of θ_2 is 0.99–1.07 of the truth from B = 100 on.

## 6. Estimator (cross-fitted, as Algorithm 1 of the paper)

1. Split the B calls into K lists. For each observed type, record R_i and Z_i, with Z_i taken from one random item
   of the type.
2. Split the observed types into two folds D1 and D2.
3. On D1, fit the q-functions:
   - K = 2: a three-class softmax over {10, 01, 11};
   - K lists: a three-class softmax over R ∈ {1, 2, ≥ 3}.
4. On D2, compute π̂ and η̂ and the per-type contribution

       φ̂_i = w_t(π̂_i) + c_t(π̂_i) η̂_i.

5. Swap the roles of D1 and D2.
6. The estimators are

       θ̂_t^IPW  = Σ_obs w_t(π̂_i)
       θ̂_t^AIPW = Σ_obs φ̂_i

7. Variance. Treating types as i.i.d.: V̂ = Σ_obs φ̂_i² − θ̂_t² / N̂. Dropping the second term gives a conservative
   variance. Alternatively, bootstrap over calls, which are the actual independent sampling units. The interval is
   θ̂_t ± 1.96 √V̂.

## 7. Extensions

- **Two-model overlap at a common budget.** θ_t^{A∩B} = E Σ_i h_t(π_i^A) h_t(π_i^B) uses the same machinery on a
  pooled type mapping, with an orthogonal correction for each model's π.
- **Choice of t.** Report the curve t ↦ θ̂_t, and treat t ≤ 2 as the robust range. Choose the reference budget B₀
  before looking at the data.
