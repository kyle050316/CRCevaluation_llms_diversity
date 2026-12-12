# Overlap between two models at a common budget

This note defines the overlap between the ideas of two models m and n as a target parameter. It follows the style of
`extrapolation_target.md`, gives two estimators, and states how they are checked. The derivations are new; they are
proof sketches to be checked.

## 1. Why not inclusion-exclusion on N

The protocol (section 8) estimates N_m, N_n and N_{m∪n}, then sets N̂∩ = N̂_m + N̂_n − N̂∪, J = N̂∩ / N̂∪ and
C_{n|m} = N̂∩ / N̂_m. Two results so far argue against this:
- Each N̂ is only a lower bound (`multilist_method.md`, section 4). A difference of lower bounds has no known sign,
  so N̂∩ is neither a lower nor an upper bound.
- The overlap of the pool-level sets is decided by the rarest ideas of each model, which the data do not show.

## 2. Target parameter

**Setup.**
- Both models' ideas are mapped to one set of types by a single clustering.
- p_i^m is the probability that one call of model m contains type i.
- The calls of the two models are independent, and calls within a model are independent.
- The comparison budget is tB calls per model. If the two models give different numbers of ideas per call, the
  budget must be matched in ideas, and the matching rule is part of the target.

**Write h_i^m = 1 − (1 − p_i^m)^{tB}.**

    θ^m_t   = Σ_i h_i^m                                  expected distinct ideas of m in tB calls
    θ^∪_t   = Σ_i [1 − (1 − h_i^m)(1 − h_i^n)]           ideas of either model
    θ^∩_t   = θ^m_t + θ^n_t − θ^∪_t = Σ_i h_i^m h_i^n    ideas both models produce

**Derived quantities.**
- J_t = θ^∩_t / θ^∪_t is the Jaccard overlap at budget tB.
- C_{n|m,t} = θ^∩_t / θ^m_t is the share of m's ideas that n also produces.
- Δ_{m|n,t} = θ^∪_t − θ^n_t is what m adds on top of n.

**Limits.**
- t = 1: the expected observed overlap at budget B.
- t → ∞: the protocol's pool-level sets (types with p > 0).
- θ^∩_t is always finite.

## 3. Identification

**Union.**
- Pair the calls: joint call j = call j of m together with call j of n.
- A joint call contains type i with probability p_i^∪ = 1 − (1 − p_i^m)(1 − p_i^n), and joint calls are independent.
  Hence θ^∪_t = Σ_i [1 − (1 − p_i^∪)^{tB}] has the same form as the single-model θ_t.
- Everything in `extrapolation_target.md` applies with "call" replaced by "joint call". List k of the union is list k
  of m plus list k of n, which is the protocol's A_m ∪ A_n construction.
- Every list mixes both models in the same way. So an idea only one model produces can still be caught by several
  lists, and positivity holds. This is unlike the failed cross-mechanism design, where list A came from one
  mechanism and list B from another.

**Intersection, direct form.**
- Assume Assumption 1 holds for each model with the same Z.
- The two models' captures are independent given Z, so E[I^m I^n | Z] = π^m(Z) π^n(Z).
- Since π w_t(π) = h_t(π),

      θ^∩_t = E Σ_{i : I_i^m = I_i^n = 1} w_t(π^m(Z_i)) w_t(π^n(Z_i)),   w_t(π) = [1 − (1 − π)^t] / π.

  This is an inverse-probability sum over the types both models were seen to produce.

## 4. Estimators

For each model, split its B calls into K lists (the same partition indices for both models), and record the number
of lists catching each type.

**(a) Inclusion-exclusion.**
- Estimate θ^m_t, θ^n_t and θ^∪_t with the K-list estimator: N̂ = n + ((K − 1)/K) f1² / (2 f2), and
  θ̂_t = N̂ [1 − (1 − n/N̂)^t]; or the augmented version with X.
- Then θ̂^∩_t = θ̂^m_t + θ̂^n_t − θ̂^∪_t.
- At t = 2 with Good–Toulmin, and the union on summed per-call counts, the difference collapses type by type under
  the Poisson approximation, to 4 × #{types seen an odd number of times by both models}. It is unbiased and uses only
  shared types.
- Two errors of opposite sign enter θ̂^∩, so it is neither a lower nor an upper bound:
  - Upward, from the types only one model produces. For such types the union's list counts are the sums of the two
    models' counts, f_r^∪ = f_r^m + f_r^n. By the Cauchy–Schwarz (Engel) inequality
    (f_1^m + f_1^n)² / (f_2^m + f_2^n) ≤ (f_1^m)² / f_2^m + (f_1^n)² / f_2^n, so if the models shared nothing,
    N̂^∪ ≤ N̂^m + N̂^n and θ̂^∩_∞ ≥ 0 = θ^∩_∞. Equality holds only when f_1/f_2 is the same for both models. This
    term is large when the overlap is small, because then θ^∩ is a small difference of two large numbers.
  - Downward, from the shared types themselves: like any Chao-type estimate, it misses the shared types that are
    rare for both models.
  - Which one wins depends on the pair and on t. This is shown empirically in section 5.

**(b) Direct.**

    θ̂^∩_t = |O_m ∩ O_n| · w_t(γ̂_m) · w_t(γ̂_n)

- γ̂_m is the K-list capture rate of model m within the types that n saw: γ̂_m = |O_m ∩ O_n| / N̂, where N̂ is computed
  from m's list counts on O_n. γ̂_n is defined the same way with the roles swapped.
- Restricting to O_n is legitimate because n's captures are independent of m's lists given the type.
- The restriction matters: shared ideas are more frequent than average, so the capture rate over all of m's types
  would overweight them.
- With X, use π̂^m(Z_i) and π̂^n(Z_i) from each model's own fit. The other model's capture count is also a valid
  covariate.

**Properties of the direct estimator.**
- It is non-negative and needs no subtraction of large numbers, so it stays stable when the overlap is small.
- At large t it leans low: within the shared subpopulation the K-list N̂ is a lower bound, so γ̂ is too high and
  w_t(γ̂) too low.
- At t = 2 it runs slightly high (1.02–1.09 in section 5). One capture rate is used for all shared types, but the sum
  is dominated by the frequent shared types, whose weights w_t(π) are smaller than w_t(γ̂).

**Variance.** A plain bootstrap over each model's calls does not work for distinct counts. A resample of M calls
contains only about 63% distinct calls, so it sees far fewer types. On the GPT pair at dist < 0.12, the
bootstrap 90% interval for gpt-6.2-sol's observed type count was [1,744, 1,853], against 2,330 observed. Until a
Chao-type bootstrap is in place (add the estimated unseen types to the pool, then resample), use the spread of the
sub-runs in section 5 at a comparable budget.

## 5. Check (`scripts/diagnose_overlap.py`)

- Each model's pool of real calls is treated as its distribution. A sub-run draws B calls per model with
  replacement.
- The truth θ^∩_t = Σ h^m h^n is exact from the pool frequencies.
- Pairs:
  - Qwen3-4B vs Qwen2.5-3B, one idea per call;
  - gpt-6.2-sol vs gpt-5.4, 20 ideas per call, 600 calls each, same prompt.
  - gpt-6.2-sol vs claude-opus-5-5 (effort high), the same design, with its own joint type mapping (`data/claude_pair`).
- Type mappings: both models' ideas are clustered together at cosine distance < 0.08, 0.12, 0.20 and 0.25. At
  < 0.12 the same idea worded by the two GPT models often falls into different types, so 0.20 is the main cut.
- Estimators: observed overlap, (a) with K = 10 and K = 2, (a) with KnowSum and Good–Toulmin, (b), and the protocol's
  N-based inclusion-exclusion at t = ∞.
- Results ([overlap_results.md](overlap_results.md)):
  - At the 0.20 and 0.25 cuts, θ̂^∩_2 is 0.95–1.07 of the truth for every 10-list method, KnowSum and Good–Toulmin,
    from B = 20 GPT calls per model. The observed overlap at budget B is only 0.69–0.80.
  - For the GPT pair (B ≥ 20), J_t and C_t are 0.83–1.20 of the truth at every t, because the shortfalls of θ̂^∩
    and θ̂^∪ cancel in the ratio. With few shared types (the Qwen pair, 3–20), the range is 0.35–1.43.
  - At the fine cuts, where the overlap is small, (a) overestimates and is unstable at large t, while (b) stays
    stable and low.
  - The share of sub-runs with (b) ≤ truth ≤ (a) is only 0–0.8, so the pair does not give an interval.
  - The gpt-6.2-sol vs claude-opus-5-5 pair repeats this at dist ≥ 0.20: 0.97–1.09 at t = 2 for the 10-list methods
    and KnowSum from B = 10, and 0.85–1.13 at t = 4; J_t is 0.86–1.18 (`REPORT_claude_vs_gpt.md`, section 4).

## 6. Total overlap (t = ∞)

**Target.** N^∩ = #{i : p_i^m > 0 and p_i^n > 0}, the number of types both models can produce, with
J_∞ = N^∩ / N^∪ and C_∞ = N^∩ / N^m. It depends on ideas that are rare for both models, so only a lower bound can be
identified.

**Counts.**
- Split each model's B calls into K lists, and let X_i and Y_i be the number of lists of m and of n that catch type i.
- Q_jk = #{X = j, Y = k}, where "+" means at least 1; s = Q_++ = |O_m ∩ O_n|; c = (K − 1)/K.
- Every call can be its own list (K = B).

**Shared-species lower bound.**

    N̂^∩ = s + A + D + E,   A = c Q_1+² / (2 Q_2+),   D = c Q_+1² / (2 Q_+2),   E = c² Q_11² / (4 Q_22)

- A counts the shared types n saw and m missed, D the reverse, and E the shared types both missed.
- Each term is a Cauchy–Schwarz lower bound in expectation, given independent lists. For E, write a_i and b_i for the
  per-list capture probabilities. Then
  E[Q_11]² = (Σ K² a b (1−a)^{K−1} (1−b)^{K−1})² ≤ Σ (1−a)^K (1−b)^K · Σ K⁴ a² b² (1−a)^{K−2} (1−b)^{K−2},
  that is, E[N_00] ≥ c² E[Q_11]² / (4 E[Q_22]). A and D follow from Chao's single-sample argument applied within
  the types the other model saw.
- This has the form of the two-community shared-species estimator of Chao et al. (2000) and the lower bound of
  Pan, Chao & Foissner (2009). It is derived here for K lists per model, and not yet checked line by line against
  those papers.
- When a doubleton count is 0, the bias-corrected form Q_1 (Q_1 − 1)/2 (or /4 for E) is used.

**Relation to the direct estimator.** At t = ∞ the direct estimator of section 4(b) is
(s + A)(s + D)/s = s + A + D + AD/s. So it is the same bound, with the doubly-missed term E replaced by the
independence product AD/s.

**Check** (`scripts/diagnose_total_overlap.py`, `figures/total_overlap.png`, [overlap_results.md](overlap_results.md) §9.4). Truth = the types
seen in both pools, with budgets up to the pool size.
- The bound and the direct estimator nearly coincide. Their median is at or below the truth for every pair, cut and
  budget.
- Their share of sub-runs at or below the truth:
  - 0.78–1.00 for the GPT pair at B ≤ 160 (a quarter of the pool);
  - 0.70–1.00 for the Qwen pair at B ≤ 1600.
- They are loose when B is small relative to the tail. GPT, dist < 0.20: 0.33, 0.51, 0.75 and 0.99 of the truth at
  B = 20, 40, 160 and 600, against 0.20, 0.28, 0.53 and 0.83 for the observed overlap.
- The protocol's inclusion–exclusion is not a bound. Its share at or below the truth is 0.29–0.97. At low overlap
  its median reaches 2.1 times the truth, and its 10% quantile is negative.
- J_∞ from the bound over the Chao bounds of N^m and N^n:
  - 0.83–1.01 of the truth for the GPT pair at dist ≥ 0.20, at every budget;
  - only 0.07–0.63 at the smallest budget for the fine cuts and the Qwen pair.
