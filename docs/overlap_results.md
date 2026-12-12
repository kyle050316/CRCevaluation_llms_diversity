# Two-model idea overlap (Q1): results

*Formerly section 9 of `REPORT_list_design.md`; translated from Chinese. Subsection numbers 9.1–9.4 are kept so that references to "report section 9.x" still resolve.*

Method: `docs/overlap_target.md`; script: `scripts/diagnose_overlap.py`; results: `data/overlap_check_{gpt,qwen}.json`; figures: `figures/overlap_cap.png`, `figures/overlap_J.png`.

**Target parameter.** The expected number of ideas that both models produce when each model makes tB calls: θ∩_t = Σ h^m h^n, where h = 1 − (1 − p)^{tB}. Derived from it:
- J_t = θ∩_t / θ∪_t: the Jaccard overlap;
- C_{n|m,t} = θ∩_t / θ^m_t: the share of m's ideas that n also produces.

t = 1 is the observed overlap at budget B. t = ∞ is the protocol's N-based target, that is, the full set of types of each pool.

**Data.**
- gpt-6.2-sol (effort high) vs gpt-5.4 (effort none, T = 1): the same prompt, 20 ideas per call, 600 calls each. The calls were generated with the Batch API and cost $4.19 (400 added calls for 6.2 cost $1.17; the 600 calls for 5.4 cost $3.02).
- Qwen3-4B default (8,000 calls) vs Qwen2.5-3B default (4,000 calls): one idea per call. These data already existed, so they cost nothing.

The two models' ideas are clustered together, so the type IDs are shared. Each sub-run draws B calls with replacement from each model's pool. There are 200 sub-runs in total.

## 9.1 A caveat first: at fine granularity, the overlap mainly reflects wording style

At dist < 0.12, each GPT model's most common types almost never appear in the other model's output. The reason is that the two models express the same idea with different sentence patterns. Canonicalization keeps the sentence pattern, so the two versions fall into different types. For example:
- gpt-6.2-sol writes "Personalized tutoring uses LLMs to explain concepts at a learner's level…";
- gpt-5.4 writes "Personal tutor explains concepts, quizzes learners…".

For such cases of the same idea across the two models, the average-linkage distance is 0.12–0.27. Truly different ideas (such as "summarize documents" vs "meeting assistant") are about 0.44 apart. So two more cuts were added, 0.20 and 0.25. They use only the CPU and make no API calls.
- At 0.20, in types such as "code help", "summarize documents" and "tutoring", each model contributes about half of the items. This cut can be taken as idea-level granularity.
- At 0.25, "brainstorming" starts to merge with "writing story plots", so this cut is already on the coarse side.

**Pool level (within the 600 calls of each model):**

| Cut | Types: 6.2 / 5.4 | Shared types | J | C₅.₄│₆.₂ | C₆.₂│₅.₄ | Share of ideas in shared types: 6.2 / 5.4 |
|---|---|---|---|---|---|---|
| 0.08 | 3,972 / 2,341 | 89 | 0.014 | 0.022 | 0.038 | 8% / 11% |
| 0.12 | 2,330 / 1,333 | 133 | 0.038 | 0.057 | 0.100 | 26% / 29% |
| 0.20 | 769 / 481 | 117 | 0.103 | 0.152 | 0.243 | 57% / 57% |
| 0.25 | 389 / 284 | 102 | 0.179 | 0.262 | 0.359 | 75% / 71% |

How to read this:
- At the 0.20 granularity, the common ideas of the two GPT models are mostly the same: 57% of each model's ideas fall in shared types.
- But their tails are largely different. Only 15% of the types 6.2 produces are also produced by 5.4, and 24% of 5.4's types are produced by 6.2.
- The size of the overlap depends first of all on granularity. J goes from 0.014 to 0.18, a difference of an order of magnitude, far larger than the estimation error. So until a mapping calibrated across models is in use, "how much 6.2 and 5.4 overlap" should not be reported as a finding.

The Qwen pair:
- At 0.12, Qwen3-4B has 75 types and Qwen2.5-3B has 939 types. They share 30 types, and J = 0.030.
- At 0.20, Qwen3-4B has only 28 types left, and the largest type holds 94% of the calls. This granularity is too coarse for it, so the results are for reference only.

## 9.2 How the estimators perform

**Main result: the GPT pair, cut 0.20.** The table gives the median "estimate / truth" of the number of shared ideas, with the 10–90% quantiles in brackets, at B = 40 calls per model (800 ideas):

| t | Observed overlap | 10 lists, inclusion-exclusion | 10 lists, direct | KnowSum, inclusion-exclusion | Good–Toulmin | 2 lists, inclusion-exclusion |
|---|---|---|---|---|---|---|
| 2 | 0.71 | 1.02 [0.76, 1.32] | 1.07 [0.80, 1.41] | 0.98 [0.74, 1.26] | 0.95 [0.60, 1.38] | 0.86 |
| 4 | 0.52 | 0.95 [0.56, 1.42] | 0.90 [0.61, 1.39] | 0.91 [0.00, 2.00] | — | 0.67 |
| 11 | 0.37 | 0.73 [0.37, 1.16] | 0.64 [0.43, 1.12] | 0.69 [−1.44, 3.19] | — | 0.48 |
| ∞ | — | 0.57 [0.28, 0.97] (Chao) | 0.49 | — | — | 0.36 |

- **t = 2:** at B = 20–160, 10-list inclusion-exclusion gives 1.01–1.03, the direct estimator 1.04–1.07 and KnowSum 0.98–1.01. At cut 0.25 the results are almost the same (inclusion-exclusion 0.98–1.04). The observed overlap, without extrapolation, is only 0.69–0.80.
- **t = 4:** 10 lists give 0.76–0.95. KnowSum has a similar median, but its 10% quantile is close to 0 or negative.
- **t = 11 and ∞:** every method is low and rises with B (at ∞, from 0.24 to 0.81). This agrees with section 8 of `REPORT_list_design.md`: the pool-level sets cannot be identified.

**J and C are much more stable than the counts** (0.20, B = 40):

| t | 2 | 4 | 11 | ∞ |
|---|---|---|---|---|
| J truth | 0.101 | 0.102 | 0.102 | 0.103 |
| J: inclusion-exclusion / direct | 0.101 / 0.108 | 0.111 / 0.105 | 0.116 / 0.104 | 0.118 / 0.104 |
| C₅.₄│₆.₂ truth | 0.159 | 0.158 | 0.153 | 0.152 |
| C: inclusion-exclusion / direct | 0.159 / 0.166 | 0.169 / 0.161 | 0.176 / 0.156 | 0.175 / 0.156 |

- Even at t = ∞, where the number of shared ideas is estimated at only half its true value, J and C are close to the truth. For GPT at the cuts 0.20 and 0.25, with B ≥ 20 and at every t, J and C from both methods are 0.83–1.20 times the truth. The reason is that θ∩ and θ∪ fall short by about the same relative amount, so the shortfalls cancel in the ratio.
- The Qwen pair has only 3–20 shared ideas, and its range is much wider (0.35–1.43).
- But this is cancellation, not identification. At fine granularity, where the overlap is very low, the shortfalls do not cancel (see below).

**When the overlap is very low (fine granularity), inclusion-exclusion is unstable, and the direct estimator is stable but low.**
- GPT, 0.12, B = 40: the true J is 0.030–0.038. Inclusion-exclusion gives 0.054 at t = 11 and ∞, which is 40–50% too high. The direct estimator gives 0.030–0.032.
- GPT, 0.08: at t = 11, inclusion-exclusion is 1.15–2.84 times the truth, and the direct estimator is 0.05–0.71 times the truth.
- The protocol's N-based inclusion-exclusion (t = ∞): at cuts 0.08 and 0.12, its J is 1.2–10 times the truth, and the smaller the budget, the higher it is. For example, for Qwen at 0.08 and B = 400, it gives J = 0.067 against a truth of 0.018. At cuts 0.20 and 0.25 it is 0.45–1.16 times the truth.
- With 2 lists, inclusion-exclusion reaches up to 21 times the truth at t = 11.
- This fits the analysis in `docs/overlap_target.md`: the types that only one model produces give inclusion-exclusion an upward error. When the two models barely overlap, (f₁ᵐ + f₁ⁿ)² / (f₂ᵐ + f₂ⁿ) ≤ (f₁ᵐ)² / f₂ᵐ + (f₁ⁿ)² / f₂ⁿ, so N̂∪ is underestimated more than N̂ᵐ + N̂ⁿ.

**The direct estimator and inclusion-exclusion do not bracket the truth.** The original idea was that the direct estimator is a lower bound and inclusion-exclusion runs high, so the truth should lie between them. But the share of sub-runs with "direct ≤ truth ≤ inclusion-exclusion" is only 0–0.8. At t = 2 both are close to the truth, and the direct estimator is even slightly higher. So this pair of estimates cannot be used as an interval.

**The Qwen pair (0.20):** at t = 2 there are only 3–9 shared ideas, so the results are very noisy: inclusion-exclusion gives 0.68–1.02, with 10–90% quantiles of about [−0.15, 1.95]. The trend in J matches GPT. At B = 400 the truth is 0.073–0.088, inclusion-exclusion gives 0.079–0.093, and the direct estimator gives 0.058–0.070.

## 9.3 What can and cannot be said

**What can be said:**
1. **At a common budget, the number of shared ideas can be extrapolated to t = 2, and in good cases to t = 4.** With 10 lists, the estimate is already 0.95–1.07 from 20 GPT calls per model (400 ideas) on. The observed overlap alone gives only 0.7.
2. **J_t and C_t are stable at idea-level granularity.** For the GPT pair they are 0.83–1.20 times the truth at every t. When there are very few shared ideas (Qwen), they can be far off. If the only need is to compare "how similar two models are", report J_t and C_t and state t.
3. **When the overlap is very low, report both the direct estimator and inclusion-exclusion.** The direct estimator is stable but low, and inclusion-exclusion can be several times too high. In this case, neither 2 lists nor the protocol's N-based inclusion-exclusion can be used.

**What cannot be said yet:**
1. **How much 6.2 and 5.4 actually overlap.** The result depends on the granularity of the mapping: J ranges from 0.014 to 0.18. The mapping must first be calibrated across models. For example, a judge could merge cross-model near-duplicate types, or a canonicalization could remove the style of the sentence patterns, with a hand check on a sample.
2. **The pool-level sets (t = ∞).** Only a lower bound can be given for the number of shared ideas; see section 9.4.
3. **Limits of the evaluation world.** The GPT pools have only 600 calls each, so the tail is truncated at p = 1/600, which favours Chao-type methods.

Budget: this experiment cost $4.19, within the $10 cap.

## 9.4 A dedicated check of the total overlap (t = ∞)

Script: `scripts/diagnose_total_overlap.py`; results: `data/total_overlap_check.json`; figure: `figures/total_overlap.png`; derivation: `docs/overlap_target.md`, section 6.

**Target.** N∩ is the number of idea types that both models can produce, that is, the types whose per-call probability p is above 0 for both models. In the evaluation world, the truth is the types that appear in both pools. This time the budget goes all the way up to the pool size: to 600 calls for GPT and to 4,000 for Qwen.

**Estimators.** Each call counts as one list. Notation:
- s: the number of types that both models saw;
- Q₁₊: the number of types seen by exactly 1 call of m and by at least 1 call of n; the other Q are defined in the same way;
- c = (K−1)/K.

1. **Shared-species lower bound:** N̂∩ = s + A + D + E.
   - A = c·Q₁₊² / (2Q₂₊): the shared types that n saw and m missed;
   - D = c·Q₊₁² / (2Q₊₂): the shared types that m saw and n missed;
   - E = c²·Q₁₁² / (4Q₂₂): the shared types that both missed.

   Each term is a lower bound in expectation, given by Cauchy–Schwarz. The form is the same as that of the two-community shared-species estimators from ecology, by Chao et al. (2000) and Pan, Chao & Foissner (2009). Here it was derived independently for K lists per model, and it has not yet been checked line by line against the original papers.
2. **Our direct estimator:** at t = ∞ it equals exactly (s + A)(s + D) / s = s + A + D + AD/s. That is, it is the same lower bound, except that E is replaced by the product AD/s under an independence assumption.
3. **The protocol's inclusion-exclusion:** N̂ᵐ + N̂ⁿ − N̂∪, with the Chao lower bound used for all three terms.

**Results:**

| | GPT, 0.20 | | | | | |
|---|---|---|---|---|---|---|
| Calls per model, B | 20 | 40 | 80 | 160 | 300 | 600 (whole pool) |
| Observed shared types | 0.20 | 0.28 | 0.39 | 0.53 | 0.68 | 0.83 |
| Shared-species lower bound | 0.33 | 0.51 | 0.63 | 0.75 | 0.89 | 0.99 |
| Direct estimator | 0.34 | 0.53 | 0.64 | 0.74 | 0.88 | 0.98 |
| Protocol inclusion-exclusion | 0.41 | 0.61 | 0.69 | 0.80 | 0.92 | 0.99 |

- **The lower bound and the direct estimator are almost the same, and they do behave as lower bounds.** For every model pair, cut and budget, the median does not exceed the truth. The share of sub-runs whose estimate does not exceed the truth is 0.78–1.00 for GPT at B ≤ 160, and 0.70–1.00 for Qwen at B ≤ 1,600.
- **How tight the lower bound is depends on how large the budget is relative to the tail.** When the budget is only 1/15 of the pool (GPT, B = 40), the bound reaches only half the truth, and it recovers about a third of the missing shared types. At a quarter of the pool (B = 160), it recovers about half.
- **The protocol's inclusion-exclusion is not a lower bound.** Its share of sub-runs at or below the truth is only 0.29–0.97. When the overlap is very low, its median reaches up to 2.1 times the truth, and its 10% quantile can even be negative. For GPT at 0.20 its median is closer to 1, but its spread is larger, so it cannot be relied on.
- **J_∞** (the shared lower bound divided by the union derived from the Chao lower bounds): for GPT at cuts 0.20 and 0.25, it is 0.83–1.01 times the truth at every budget, because the numerator and the denominator are both low and partly cancel. But at the fine cuts and for the Qwen pair, it is only 0.07–0.63 times the truth at the smallest budget.

**Actual lower bounds from all calls** (600 calls each for GPT, 4,000 each for Qwen):

| Model pair, cut | Observed shared types | Shared lower bound | N lower bound: m / n | J_∞ | C_{n│m} | C_{m│n} |
|---|---|---|---|---|---|---|
| 6.2 vs 5.4, 0.12 | 133 | 245 | 4,462 / 2,543 | 0.036 | 0.055 | 0.096 |
| 6.2 vs 5.4, 0.20 | 117 | 186 | 1,108 / 668 | 0.117 | 0.168 | 0.279 |
| 6.2 vs 5.4, 0.25 | 102 | 154 | 561 / 358 | 0.201 | 0.274 | 0.429 |
| Qwen3-4B vs Qwen2.5-3B, 0.12 | 25 | 39 | 128 / 1,727 | 0.022 | 0.308 | 0.023 |
| Qwen3-4B vs Qwen2.5-3B, 0.20 | 18 | 35 | 35 / 318 | 0.109 | 0.982 | 0.110 |

How to read this:
- At the 0.20 granularity, the two GPT models share at least about 186 ideas, 59% more than observed.
- Almost all the ideas Qwen3-4B can produce are also among Qwen2.5-3B's ideas (C ≈ 0.98 at 0.20).

**Limitations.**
- In the evaluation world, the pool tail is truncated at 1/M, so at B = M the lower bound almost equals the truth. The real distributions have rarer ideas, so the numbers in the table above are lower bounds of unknown tightness. The results at B ≪ M are closer to the real situation: there the lower bound may be only about half the truth.
- As with the total N, reporting a point estimate would need assumptions about the tail, for example a δ sensitivity analysis like that of DRK. This has not been done yet.
