# Two-list design and Z: results report (2026-11-28)

This follows the 4-step plan you approved: 1. fix the evaluation; 2. test the design of list B with Qwen; 3. keep only the useful Z; 4. finally, validate with GPT-6.2-sol.

One extra check was added: mechanism-matched Z.

All numbers are "estimate / truth": 1 means unbiased. Medians are taken over 50 sub-runs.

## Conclusions

1.  **The evaluation method and code are correct.** IPW computed with the true π lies between 0.86 and 1.08 for every design and every budget, and the curves are flat. So the bias has only two sources: Z is not good enough, and the two lists depend on each other.
2.  **Changing the mechanism that produces list B does not help; it makes things worse.**
    - Random domain, another model: the two sides mostly produce **different** ideas. Ideas that only one side can produce make up 85–99%, which violates positivity. Chapman rises from about 0.5 to 1.3–6x; IPW is worse, up to 18x.
    - Persona prompt: barely changes the distribution, and is as low as i.i.d.
3.  **Using the same mechanism (the same pool) for both lists is the right design.** The two lists are then independent given the idea. All remaining dependence comes from differences in per-call probability across ideas (the long tail).
    - Switching to a flatter same-mechanism pool (both random domain, both persona, or both another model) does not change this: at the same pool size, the overlap ratio is the same as for i.i.d.
4.  **Z is still the bottleneck, and it is weaker than written below.** A follow-up cross-fitting check found that two Z, the core-sentence and canonical-sentence log-probs, leak the capture count; see the correction in section 4.1. With the leak removed, they are almost the same as Chapman.
    - The cross-validated R² of the current Z for log frequency is only 0.2–0.4.
    - IPW with the three Z combined can have a median close to 1, but at small budgets its 90th percentile is often 2–15x. It is unstable.
    - Mechanism-matched Z (scored under the idea's own domain or persona prompt, or averaged over 30 domains) is barely better than the original Z.
5.  **The GPT-6.2-sol validation (\$2.55) agrees with Qwen.**
    - Default vs random domain: Chapman 1.1 → 4.7x (1.8 → 12x at threshold 0.08).
    - i.i.d.: 0.3 → 0.8.
    - Both random domain: 0.8–0.93, but this 200-call pool is too small to express the long tail, so the result is optimistic.

## 1. Evaluation fix

- In each sub-run, each of the two lists draws independent calls with replacement from **its own pool**.
- The truth is defined as the number of idea types that either pool can produce, that is, "the number of ideas that either mechanism can produce".
- IPW with the true π = 1 − (1−pA)\^nA (1−pB)\^nB gives 0.86–1.08 for every design and budget. This shows that the evaluation world and the code are both correct.
- The overshoot caused by the earlier sampling without replacement is gone.

## 2. Design of list B (Qwen3-4B)

Each question has 20,000 calls in total: 8,000 default, and 4,000 each for random domain, persona prompt and Qwen2.5-3B. The four pools are clustered together.

**Overlap ratio**

Overlap ratio = N Σ πA πB / (Σ πA Σ πB), where πX is the probability that list X captures an idea at that budget.

- 1 means the two lists are independent;
- above 1, Chapman is low;
- below 1, Chapman is high;
- Chapman ≈ truth / overlap ratio.

**Q1 (uses of an LLM), threshold 0.08**

| Design | Union types | Only one side can produce | Overlap ratio B=200 → 3200 | Chapman B=200 → 800 → 3200 | IPW (3 Z) |
|----|----|----|----|----|----|
| i.i.d. (both default) | 174 | 0% | 4.45 → 1.45 | 0.22 → 0.41 → 0.69 | 0.79 → 0.89 → 0.92 |
| B = random domain | 1,102 | 99% | 0.52 → 0.14 | 0.88 → 3.21 → 5.87 | 0.65 → 3.65 → 2.04 |
| B = persona prompt | 545 | 80% | 5.51 → 1.36 | 0.18 → 0.38 → 0.73 | 2.11 → 5.09 → 3.21 |
| B = Qwen2.5-3B | 2,069 | 98% | 0.60 → 0.33 | 0.60 → 1.86 → 2.85 | 0.65 → 5.18 → 7.44 |
| A domain, B persona | 1,364 | 96% | 1.03 → 0.29 | 0.70 → 1.59 → 3.36 | 1.82 → 3.95 → 14.45 |
| Both random domain | 941 | 0% | 3.51 → 1.21 | 0.28 → 0.52 → 0.83 | 0.45 → 0.65 → 0.88 |
| Both persona prompt | 479 | 0% | 4.16 → 1.23 | 0.24 → 0.49 → 0.82 | 0.41 → 0.66 → 0.87 |
| Both Qwen2.5-3B | 1,932 | 0% | 3.11 → 1.18 | 0.30 → 0.55 → 0.84 | 1.20 → 1.08 → 0.93 |

**Q2 (why reasoning fails), threshold 0.08**

| Design | Union types | Only one side can produce | Overlap ratio B=200 → 3200 | Chapman B=200 → 800 → 3200 | IPW (3 Z) |
|----|----|----|----|----|----|
| i.i.d. | 861 | 0% | 7.21 → 1.50 | 0.13 → 0.35 → 0.66 | 0.86 → 0.93 → 0.89 |
| B = random domain | 2,490 | 90% | 4.47 → 0.74 | 0.20 → 0.58 → 1.31 | 0.81 → 11.0 → 17.7 |
| B = persona prompt | 1,135 | 65% | 8.32 → 1.54 | 0.11 → 0.31 → 0.65 | 0.66 → 1.44 → 1.80 |
| B = Qwen2.5-3B | 3,371 | 94% | 1.81 → 0.56 | 0.45 → 0.90 → 1.79 | 0.39 → 1.05 → 3.36 |
| Both random domain | 1,872 | 0% | 2.77 → 1.18 | 0.33 → 0.58 → 0.84 | 1.03 → 0.81 → 0.92 |
| Both persona prompt | 666 | 0% | 4.65 → 1.23 | 0.22 → 0.49 → 0.81 | 1.36 → 1.00 → 0.92 |

Results at threshold 0.12 point the same way. The full curves are in `figures/mech_flatness_*.png`, `figures/mech_chapman.png` and `figures/mech_dependence.png`.

**The selection rule fixed in advance is not enough.** The original rule picks the mechanism whose overlap ratio is closest to 1, with the ratio computed from the per-call frequency p. But this ratio only describes very small budgets. The overlap ratio itself changes with budget: cross-mechanism designs are close to 1 at small budgets and far below 1 once the budget is large.

## 3. Why cross-mechanism designs fail: positivity

- Most ideas that the random-domain prompt or another model produces are ideas the default prompt **never** produces, and the reverse also holds.
- Both lists can never capture these ideas together (pattern "11"), so q12 / (q1 q2) is undefined for them. No Z can fix this.
- This was checked with an oracle Z: Z equals the true frequency of each idea type in each of the two lists. This is only a ceiling check, since it uses pool counts.
  - Cross-mechanism designs are still 1.2–1.8x at B = 3200, and 0.9–2.2x at B = 800.
  - Same-mechanism designs have medians of 1.08–1.31 at B = 800 and 1.02–1.03 at B = 3200.
- This is at heart the same problem as the earlier sampling without replacement: as long as some ideas cannot enter "11", the two lists become negatively dependent, and both Chapman and IPW are biased high.

## 4. Z

**Cross-validated R² of each Z for log frequency**

| Pool | Core-sentence log-prob | Canonical-sentence log-prob (new) | Mode similarity | Canonical-sentence log-prob under own prompt (new) | Combined |
|----|----|----|----|----|----|
| Q1 default pool | 0.20–0.23 | 0.17–0.22 | 0.13–0.21 | Same as canonical-sentence log-prob | 0.35–0.38 |
| Q1 random-domain pool | 0.08–0.11 | 0.11–0.16 | 0.00 | 0.11–0.17 | 0.20–0.28 |
| Q2 default pool | 0.17–0.23 | 0.19–0.27 | 0.10–0.12 | Same as canonical-sentence log-prob | 0.31–0.39 |
| Q2 random-domain pool | 0.11–0.21 | 0.16–0.26 | 0.04–0.08 | 0.19–0.31 | 0.26–0.41 |

The canonical-sentence log-prob under own prompt uses each idea's own prompt (domain or persona) in the domain pool or persona pool. The default pool has no separate prompt, so there it equals the canonical-sentence log-prob.

- **IPW with the three Z combined.** In the i.i.d. and same-pool designs, the median at B ≥ 400 is mostly 0.6–1.0, better than Chapman. But at B ≤ 400 the 90th percentile is often 2–15x (in a few cases up to 40x), and the mean sometimes reaches 2–5x. The cause is that the weights 1/π̂ explode. So the bias only shrinks and the estimate does not become stable. This does not count as an improvement.
- **Mechanism-matched Z.** The canonical sentence gets a log-prob score under each idea's own domain or persona prompt. This choice was fixed in advance on principle, not picked to make the curves flat. It turns out almost the same as the original canonical-sentence log-prob:
  - Q1, both random domain: 0.36 / 0.59 / 0.85 (B = 200 / 800 / 3200), against 0.35 / 0.59 / 0.84 originally.
  - Q2, both random domain: 0.53 / 0.82 / 0.92, against 0.50 / 0.73 / 0.90 originally.
  - See `figures/ownz.png`.
- **Average probability over 30 domains (Q1 domain pool only):** each idea's canonical sentence is scored once under each of the 30 domains, and the scores are averaged. This does not depend on which domain the idea actually came from. It gives no improvement either: the R² on the domain pool is 0.16 (threshold 0.12) and 0.12 (threshold 0.08), against 0.16 and 0.11 for the canonical-sentence log-prob. With both lists on random domain, estimate / truth at B = 200 / 800 / 3200 is 0.36 / 0.59 / 0.84, exactly the same as the canonical-sentence log-prob (threshold 0.08: 0.33 / 0.58 / 0.86, against 0.31 / 0.59 / 0.86 for the canonical-sentence log-prob).

## 4.1 Correction: Z leaked the capture count; cross-fitting is not the cause (addendum)

**Cross-fitting.** The earlier IPW did not use cross-fitting: the softmax was fit on the same set of seen types on which π̂ was then computed (the 5 folds in cvsel were used only for model selection). Adding 5-fold cross-fitting (stratified by capture pattern, so each type's π̂ comes from a model that never saw it) barely changes the results. For single Z, the difference at B ≥ 400 is ≤ 0.03. With the three Z combined, the median at B ≤ 200 is slightly higher and the spread slightly larger. So the problem is not cross-fitting.

**The real problem: Z uses all items captured in that sub-run.** - The core-sentence log-prob and canonical-sentence log-prob (including the own-prompt and 30-domain-average versions) take a log-mean-exp over all captured items of a type. - The more items, the closer the log-mean-exp gets to their maximum, so types captured more often get a higher Z. Types captured by both lists (11) have more items, so their Z is mechanically raised. - Measured: the log-mean-exp of the canonical-sentence log-prob exceeds the value from "one random item" by 9–19 (in units of summed log-prob) on 11 types, and by only 0.4–2 on types captured by one list only. - This amounts to sneaking the capture count into Z, which violates the premise that "Z does not vary with the capture pattern".

**After switching to one random item per type to compute Z** (so the distribution of Z does not depend on how many times a type was captured):

| Threshold 0.08, B = 200 / 800 / 3200 | Chapman | Canonical, all items | Canonical, one item | Three Z, all items | Three Z, one item |
|----|----|----|----|----|----|
| Q1 i.i.d. | 0.22 / 0.41 / 0.69 | 0.27 / 0.47 / 0.73 | 0.23 / 0.42 / 0.69 | 0.85 / 0.93 / 0.82 | 0.45 / 0.52 / 0.72 |
| Q1 both random domain | 0.28 / 0.54 / 0.82 | 0.32 / 0.60 / 0.84 | 0.29 / 0.54 / 0.82 | 0.46 / 0.67 / 0.87 | 0.34 / 0.56 / 0.83 |
| Q2 i.i.d. | 0.14 / 0.36 / 0.65 | 0.22 / 0.50 / 0.73 | 0.15 / 0.37 / 0.66 | 1.55 / 0.97 / 0.85 | 0.31 / 0.46 / 0.72 |
| Q2 both random domain | 0.35 / 0.56 / 0.85 | 0.62 / 0.71 / 0.90 | 0.47 / 0.59 / 0.86 | 1.24 / 0.82 / 0.94 | 0.57 / 0.64 / 0.87 |

- With the leak removed, the canonical-sentence log-prob is almost the same as Chapman. The three Z combined are still a little above Chapman. This comes from the small amount of real information left in mode similarity and the core-sentence log-prob (mode similarity uses an arithmetic mean and gives the same result with all items or one item, so it does not leak). They also no longer explode: for Q2 at B = 200, the 90th percentile drops from 6–23x to 0.6–1.7x.
- The same leak also inflated the R² table in section 4. Recomputed against the pool counts with only one item per type, the R² of the canonical-sentence log-prob is −0.06 to 0.03. The core-sentence log-prob gives 0.12–0.13 on the Q1 default pool and 0.01–0.05 on the other pools.
- Results not affected: IPW with the true π, the oracle Z (a fixed value per type), the conclusions on list design and positivity, and the overlap-ratio analysis.
- Future Z must be computed from a fixed number of items per type (for example, one at random), or must not depend on the captured items at all.

Script: `scripts/diagnose_crossfit.py`; results: `data/qwen_mech/diagnose_crossfit_{q1,q2}.json`.

## 5. GPT-6.2-sol validation

- Setup: Q1, effort high, 20 items per call; 200 default calls and 200 random-domain calls. Total \$2.55, within the \$5 cap.
- Sub-runs draw with replacement from each list's own 200-call pool. IPW with the true π is 1.00 throughout, so the code is correct.
- Results are in `figures/gpt_mech.png`.

| Design (threshold 0.12) | True types | Overlap ratio | Chapman, 5 → 20 → 80 calls per list | IPW (Z = list position) |
|----|----|----|----|----|
| i.i.d. | 1,155 | 3.64 → 1.22 | 0.28 → 0.51 → 0.82 | 0.33 → 0.54 → 0.83 |
| Default vs random domain | 3,934 | 0.52 → 0.20 | 1.08 → 2.61 → 4.72 | 2.06 → 3.09 → 4.89 |
| Both random domain | 2,880 | 1.44 → 1.12 | 1.16 → 0.81 → 0.88 | 1.19 → 0.84 → 0.89 |

- **Where it agrees with Qwen.** Cross-mechanism designs fail; i.i.d. is low; list position carries almost no extra information, and its results nearly coincide with Chapman.
- **Both random domain: looks good, but is optimistic.**
  - In the domain pool, 78–89% of ideas appear in only one call. This 200-call "world" cannot express the long tail.
  - A check with smaller pools (10 calls per list): with pools of 50, 100 and 200 calls, the overlap ratio is 1.08, 1.19 and 1.39 (threshold 0.12). The larger the pool, the stronger the dependence.
  - So in the real world, Chapman for this design would be below 0.8–0.9.
- **What is real.** With the same 200-call pools, the most frequent idea in the domain pool appears in only 5–7% of calls, against 28–71% in the default pool. In other words, the random domain removes the ideas that "appear almost every time" and so removes part of the dependence.

## 6. Suggested next steps

**(1) Stop changing the mechanism that produces the lists.** Using the same mechanism for both lists (i.i.d. or the same pool) is the only design that satisfies positivity. The remaining problem is entirely heterogeneity, which only Z or modeling can address.

**(2) Reconsider the estimation target (most important).** Our truth is the number of ideas that appear in a pool of 4,000–8,000 calls, and many of these ideas have a per-call probability far below 1/B.

- Without strong covariates, extrapolating the number of unseen species from B calls is reliable only up to about log B times B (Orlitsky, Suresh, Wu 2016, PNAS). So asking for flat curves from B = 100–200 on is impossible on information grounds.
- There are two feasible alternative targets:
  - the number of ideas with per-call probability ≥ τ (for example, τ = 1/1000);
  - how many new ideas would appear if another t times the budget were drawn (t ≤ log B).
- Flatness can be checked directly on the current data for both.

**(3) If the total must be estimated, use K \> 2 lists.**

- Split the budget into K = 5–10 same-mechanism lists. Use the Huggins–Alho conditional likelihood with Z as covariates, and add a residual heterogeneity term (Mh type).
- Compare against the Chao lower bound, the jackknife and KnowSum.
- The distribution of capture counts across many lists itself carries information about heterogeneity, which two lists cannot give. The IPW intuition (weighting by 1/π) stays the same.

**(4) Little room is left on the Z side.** Z already tried:

- log-prob: core sentence, canonical sentence, under the own prompt, 30-domain average;
- mode similarity, self-rated probability, multiple-choice preference, 4 ratings.

The best combined R² is about 0.4. Even a fully exact oracle Z is unstable at small budgets. To continue, first use oracle simulations to estimate the minimum R² needed for flatness to meet a given standard. Then decide whether new Z are worth looking for.

**Cost.** GPT cost only \$2.55. Everything else ran on the local GPU, one job at a time. No Colab or high-end compute was rented.

## 7. Multi-list check (Dulce Rubio & Kennedy identification, addendum)

The mathematical derivation of the method is in `docs/multilist_method.md` (in English). The script is `scripts/diagnose_multilist.py`, and the figures are `figures/multilist_{N,D}_thr{08,12}.png`.

**Method.** - The same B calls are cut into K exchangeable lists, K = 2, 4, 10, 20 and B (one call per list). - Identification assumption: two lists are independent given X only among "types that all the other lists missed". - By exchangeability, average over all list pairs: the odds for unseen types are ((K−1)/(2K))·q\_(1)² / q\_(2), where q\_(r) is the fraction of seen types that exactly r lists captured. - N̂ = Σ_obs (1 + odds). Without X this is Chao (1987); with K = 2 it is our original two-list estimator. - J = 3 is the three-list version with no highest-order interaction. X is the core-sentence log-prob and mode similarity computed from one random item per type, so it does not leak the capture count.

**Results for N** (threshold 0.08, median estimate / truth, B = 200 / 800 / 3200; the number in parentheses after J = 3 is the 90th percentile at B = 200):

| Pool | Chapman | J=2, 10 lists, no X | J=2, 10 lists, with X | J=3, 10 lists, no X |
|----|----|----|----|----|
| Q1 default | 0.21 / 0.41 / 0.69 | 0.36 / 0.57 / 0.87 | 0.66 / 0.73 / 0.97 | 0.86 / 0.93 / 1.07 (9.6) |
| Q1 random domain | 0.29 / 0.54 / 0.82 | 0.42 / 0.69 / 0.92 | 0.51 / 0.73 / 0.93 | 1.14 / 1.06 / 1.02 (3.3) |
| Q1 persona | 0.24 / 0.47 / 0.81 | 0.38 / 0.70 / 0.94 | 0.46 / 0.75 / 0.95 | 1.00 / 1.20 / 1.05 (2.8) |
| Q2 default | 0.14 / 0.37 / 0.66 | 0.28 / 0.54 / 0.84 | 0.43 / 0.64 / 0.86 | 1.14 / 0.97 / 1.13 (9.6) |
| Q2 random domain | 0.34 / 0.56 / 0.84 | 0.47 / 0.70 / 0.95 | 0.58 / 0.76 / 0.95 | 1.38 / 1.31 / 1.04 (4.1) |
| Q2 persona | 0.22 / 0.48 / 0.82 | 0.42 / 0.69 / 0.95 | 0.60 / 0.74 / 0.97 | 1.16 / 1.25 / 1.08 (8.4) |

- **Multi-list J = 2 is 0.1–0.2 above Chapman at every budget, but still low.** Its expected-count version (without sampling noise) is almost the same as the median, so the shortfall is entirely bias. This is exactly the theoretical lower bound (Cauchy–Schwarz).
- **Raising K from 2 to 10 gives the largest gain; raising it further to B changes almost nothing.** This matches theory: conditioning on "missed by the other lists" removes the head, and no K, however large, removes the heterogeneity among rare types.
- **A clean X helps a little,** mainly in the default pool.
- **J = 3 is close to 1 at B ≥ 800, but it overestimates by 10–30% and is very unstable at B ≤ 400.** J = 3 with X explodes. A hybrid added after the fact (J = 2 with X times the third-order correction without X) is worse and is not recommended.
- **Diagnosis.** The δ that would make J = 2 exact (the log OR of two lists among types the other lists missed) and its observable proxy (the log OR among types that exactly one other list captured) have the same order of magnitude, but they are not equal. In the Q1 default pool at small budgets, the proxy is too small (B = 200: 1.13 vs 1.65). At large budgets it is too large (Q2 random domain, B = 800: 0.80 vs 0.50). So J = 3 is neither an upper nor a lower bound, and how to set δ is still open.

**Budget-referenced target D(tB)** (the expected number of distinct ideas from t·B calls, J = 2, no X, B = 200 / 800 / 3200):

| Pool | D(2B), 2 lists | D(2B), 10 lists | D(4B), 2 lists | D(4B), 10 lists |
|----|----|----|----|----|
| Q1 default | 0.82 / 0.84 / 0.88 | 1.01 / 1.01 / 1.03 | 0.61 / 0.66 / 0.76 | 0.93 / 0.89 / 0.95 |
| Q1 random domain | 0.94 / 0.91 / 0.91 | 1.01 / 1.00 / 0.99 | 0.76 / 0.75 / 0.84 | 0.93 / 0.90 / 0.94 |
| Q1 persona | 0.90 / 0.85 / 0.91 | 1.05 / 1.02 / 1.00 | 0.67 / 0.66 / 0.83 | 0.94 / 0.93 / 0.96 |
| Q2 default | 0.87 / 0.89 / 0.88 | 1.06 / 1.03 / 1.01 | 0.62 / 0.70 / 0.74 | 0.96 / 0.92 / 0.94 |
| Q2 random domain | 0.97 / 0.94 / 0.93 | 1.00 / 0.99 / 1.00 | 0.88 / 0.80 / 0.86 | 0.96 / 0.93 / 0.97 |
| Q2 persona | 0.89 / 0.88 / 0.92 | 1.05 / 1.02 / 1.01 | 0.67 / 0.70 / 0.84 | 1.01 / 0.94 / 0.97 |

- **With 10 lists, D(2B) is 0.99–1.07 from B = 100 on, and the curve is flat.** The 10th–90th percentiles lie within 0.85–1.24 at B = 200 and within 0.93–1.13 at B = 3200.
- **D(4B) is 0.89–1.01, slightly low.**
- **With two lists, D(2B) is only 0.82–0.97, and D(4B) only 0.61–0.88.** My earlier derivation that "extrapolating two lists to double the budget is almost unbiased" was wrong. It assumed that each type has a small capture probability, but head types are almost certain to be captured, so the approximation fails.
- **KnowSum estimates the number of types seen after drawing another 10 times the calls, not N.** It is close to 1 at B ≥ 800 only because 10B happens to be close to the pool size. It cannot be compared directly with N.

**Conclusion.** - D(tB) with ≥ 10 same-mechanism lists and t ≤ 2 (at most 4) is a target that CRC can estimate and that passes the flatness check from small budgets on. - For N itself, multi-list J = 2 gives a reliable lower bound, much better than two-list Chapman; the point estimate still depends on δ.

### 7.1 Extrapolation compared with KnowSum (addendum)

KnowSum is your original baseline: the observed count plus the smoothed Good–Toulmin (SGT, binomial smoothing, k = 8) estimate of "the number of new types that would appear in another (t − 1)·B calls". This is exactly an estimate of D(tB). Its default of t = 10 extra multiples corresponds to D(11B). The table below gives medians (estimate / truth) at threshold 0.08 and B = 200 / 800 / 3200; the parentheses give the 10th–90th percentiles at B = 200.

| Pool | D(2B): 10 lists / KnowSum | D(4B): 10 lists / KnowSum | D(11B): 10 lists / KnowSum |
|----|----|----|----|
| Q1 default | 1.01 / 1.01 / 1.03; 0.96 / 1.00 / 1.00 | 0.93 / 0.89 / 0.95; 1.02 / 1.04 / 0.98 | 0.66 / 0.68 / 0.87 (0.45–1.15); 1.08 / 1.12 / 0.99 (−0.67–1.90) |
| Q1 random domain | 1.01 / 1.00 / 0.99; 1.01 / 1.00 / 0.98 | 0.93 / 0.90 / 0.94; 0.98 / 0.99 / 0.99 | 0.67 / 0.73 / 0.92 (0.53–0.83); 0.83 / 0.97 / 1.00 (0.54–1.12) |
| Q2 default | 1.06 / 1.03 / 1.01; 1.02 / 1.00 / 0.99 | 0.96 / 0.92 / 0.94; 0.92 / 0.96 / 0.99 | 0.65 / 0.68 / 0.85 (0.47–1.24); 0.71 / 0.82 / 1.07 (0.40–1.18) |
| Q2 random domain | 1.00 / 0.99 / 1.00; 0.99 / 0.99 / 0.99 | 0.96 / 0.93 / 0.97; 0.96 / 0.98 / 0.98 | 0.79 / 0.76 / 0.95 (0.61–0.92); 0.76 / 0.99 / 0.99 (0.62–0.86) |

- **t = 2:** 10-list S-DRK, KnowSum and unsmoothed Good–Toulmin are all within 0.96–1.07: essentially unbiased, with similar spread. Two lists give only 0.82–0.98.
- **t = 4:** KnowSum has a slightly better median (0.92–1.04, against 0.89–1.01 for S-DRK), but a much wider spread in the head-heavy default pools. For example, for Q1 default at B = 200, KnowSum's 10th–90th percentiles are 0.15–1.50, against 0.68–1.33 for S-DRK.
- **t = 11 (KnowSum's default horizon):** S-DRK is stable but low (0.56–0.95), because it uses "Chao lower bound + homogeneous extrapolation" and in the end saturates at the lower bound on N. KnowSum's median is closer to 1 (0.71–1.12), but it is extremely unstable at small budgets, and its 10th percentile is even negative. On the full pools (section 8), for the Qwen3-4B default pool, Q1, threshold 0.08, KnowSum gives D(11M) = 157, fewer than the 174 types already seen.
- **Conclusion:** for extrapolation up to 2x, the three methods agree and can be used safely. At 4x, each of the two has either bias or spread. At 10x, S-DRK gives a stable lower bound and KnowSum a very noisy point estimate; neither is reliable. This matches SGT theory: the reliable extrapolation factor only reaches about log n.

### 7.2 Checking extrapolation on GPT-6.2-sol data (addendum)

Script: `scripts/diagnose_gpt_extrap.py`; results: `data/gpt_mech/extrap_check.json`; figure: `figures/gpt_extrap.png`.

**Method.** - Both pools are GPT-6.2-sol outputs on Q1: 200 default-prompt calls and 200 random-domain calls, 20 ideas per call. Each pool is treated as the true distribution. - Each sub-run draws B calls with replacement, B = 10, 20, 40, 80, 160, with 200 repeats per budget. - A call captures a type if one of that call's 20 ideas belongs to it. p_i = the fraction of calls in the pool that contain the type, and the truth is D(tB) = Σ [1 − (1 − p_i)\^{tB}]. - No covariates. Without X, the augmented estimator and IPW are identical.

**Results** (threshold 0.08, medians at B = 20 / 40 / 160; the parentheses give the 10th–90th percentiles at B = 160):

| Pool | Extrapolation | 10 lists | 2 lists | KnowSum |
|----|----|----|----|----|
| Default (1,797 types) | D(2B) | 1.02 / 1.01 / 1.01 | 0.96 / 0.92 / 0.94 | 1.02 / 1.00 / 1.00 |
|  | D(4B) | 0.97 / 0.95 / 0.97 (0.87–1.09) | 0.84 / 0.77 / 0.87 | 1.01 / 0.99 / 0.99 (0.73–1.26) |
|  | D(11B) | 0.75 / 0.78 / 0.96 (0.85–1.07) | 0.58 / 0.58 / 0.84 | 0.90 / 0.97 / 0.97 (0.26–1.74) |
| Random domain (3,443 types) | D(2B) | 1.00 / 1.01 / 1.01 | 1.05 / 1.01 / 0.99 | 1.00 / 1.00 / 1.01 |
|  | D(4B) | 1.00 / 1.00 / 1.00 (0.88–1.15) | 1.13 / 0.99 / 0.95 | 0.98 / 0.99 / 1.06 (0.76–1.36) |
|  | D(11B) | 0.98 / 0.95 / 0.99 (0.86–1.18) | 1.36 / 0.93 / 0.94 | 0.81 / 0.97 / 1.15 (0.28–2.01) |

- **Consistent with the Qwen conclusions.**
  - t = 2: 10 lists, KnowSum and Good–Toulmin are all within 1.00–1.02.
  - t = 4: 10 lists are slightly low (0.94–1.00) but have a smaller spread. KnowSum's median is near 1, and its spread grows with the budget.
  - t = 11: 10 lists are stable and low on the default pool. KnowSum's median is close to 1, but at B = 160 its 10th–90th percentiles span as wide as 0.26–1.74.
  - 5 lists, 10 lists and one list per call give nearly the same results; 2 lists are clearly worse.
- **The GPT evaluation world is more lenient than the Qwen one.**
  - The pool has only 200 calls, so every type has p of at least 1/200; no idea is rarer than that.
  - In the random-domain pool, 89% of types appear in only one call. Almost all of these have p of exactly 1/200, so rare types are nearly homogeneous. This is exactly the assumption of Chao-type methods. So 10 lists stay close to 1 on the random-domain pool even when extrapolating 11x.
  - Real models have longer and less even tails, so real performance at 11x extrapolation will be worse than here. Rare types in the default pool are less homogeneous, and there 10 lists are still low.
  - At B = 10 (random-domain pool), f₂ is often 0, so the results are unstable and should not be interpreted.

## 8. Estimating the total N with multiple lists (full pools, addendum)

Script: `scripts/estimate_total.py`; results: `data/estimate_total.json`; figure: `figures/total_N_growth.png`. There are no sub-runs here. Instead, all calls of each pool are used to estimate the total number of types N of the generating mechanism itself. - J = 2 (S-DRK, no X): for K = 10 and 20, averaged over 20 random splits; K = M means each call is its own list, and then this is the Chao estimate, reported with the Chao (1987) 95% interval. - J = 2 with X: computed for Qwen only, with X from one random item per type. - J = 3 and one-sided sensitivity δ = 1: show how much higher than the lower bound N might be. - Extrapolation D(2M), D(11M): compares three methods, namely ours (S-DRK + homogeneous extrapolation), Good–Toulmin and KnowSum.

**Threshold 0.08** (M is the number of calls; f₁ share is the fraction of types that appear in only one call):

| Case | M | Seen n | f₁ share | N lower bound (J = 2, K = M) [95% interval] | With X | J = 3 | δ = 1 | D(2M): ours / GT / KnowSum | D(11M): ours / KnowSum |
|----|----|----|----|----|----|----|----|----|----|
| Qwen3-4B default, Q1 | 8,000 | 174 | 40% | 265 [223, 343] | 374 | 279 | 421 | 234 / 220 / 221 | 265 / 157 |
| Qwen3-4B random domain, Q1 | 4,000 | 941 | 53% | 1,714 [1,547, 1,927] | 1,730 | 2,482 | 3,043 | 1,365 / 1,308 / 1,318 | 1,714 / 1,900 |
| Qwen3-4B persona, Q1 | 4,000 | 479 | 56% | 1,027 [866, 1,254] | 1,075 | 2,256 | 1,969 | 735 / 728 / 710 | 1,026 / 1,815 |
| Qwen2.5-3B default, Q1 | 4,000 | 1,932 | 73% | 5,747 [5,172, 6,424] | 5,925 | 13,450 | 12,303 | 3,215 / 3,144 / 3,144 | 5,684 / 7,071 |
| Qwen3-4B default, Q2 | 8,000 | 861 | 56% | 1,699 [1,512, 1,940] | 1,969 | 3,021 | 3,139 | 1,286 / 1,232 / 1,246 | 1,698 / 2,198 |
| Qwen3-4B random domain, Q2 | 4,000 | 1,872 | 68% | 4,503 [4,111, 4,964] | 5,049 | 8,001 | 9,024 | 2,966 / 2,936 / 2,921 | 4,491 / 6,422 |
| Qwen3-4B persona, Q2 | 4,000 | 666 | 64% | 1,824 [1,527, 2,223] | 2,016 | 6,368 | 3,813 | 1,089 / 1,036 / 1,047 | 1,811 / 2,726 |
| Qwen2.5-3B default, Q2 | 4,000 | 2,728 | 79% | 9,088 [8,284, 10,008] | 12,219 | 17,296 | 20,016 | 4,637 / 4,572 / 4,574 | 8,909 / 9,765 |
| GPT-6.2-sol default, Q1 | 200 (4,000 ideas) | 1,797 | 69% | 4,919 [4,429, 5,501] | — | 12,299 | 10,284 | 2,938 / 2,872 / 2,866 | 4,886 / 6,625 |
| GPT-6.2-sol random domain, Q1 | 200 (4,000 ideas) | 3,443 | 89% | 20,222 [18,060, 22,703] | — | 65,579 | 49,052 | 6,300 / 6,278 / 6,268 | 17,627 / 16,707 |

At threshold 0.12, the lower bounds are, in order: - Q1: 110, 1,069, 473, 1,727; - Q2: 610, 1,342, 475, 2,469; - GPT: 2,470, 9,309.

**How to read this.** - **N can only be given a lower bound.** The lower bound keeps rising with the number of calls (see the figure). Going from half the calls to all of them raises the lower bound by another 30–60%: for example, from 1,274 to 1,699 for the Qwen3-4B default pool on Q2, and from 3,465 to 4,919 for the GPT default pool. So the data are still far from "seeing" N, and any point estimate of N depends on assumptions about the tail. - **The uncertainty above the bound is large.** J = 3 and δ = 1 give 1.1–3.5 times the lower bound. The 95% interval of the lower bound reflects only sampling error, not this bias. - **The choice of K barely affects the lower bound** (K = 10, 20 and M differ by ≤ 8%). With X, the lower bound rises by 0–35%. - **Extrapolation to 2x the budget is stable.** The D(2M) values of our method, Good–Toulmin and KnowSum differ by 1–7% in every case. This is the most reliable quantity and the one most worth reporting. At 11x the three begin to diverge, and on the Qwen3-4B default pool, Q1, KnowSum falls below the number of types already seen. - **Comparing mechanisms.** For the same question and the same granularity, the random-domain prompt, the persona prompt and Qwen2.5-3B are all far more diverse than the Qwen3-4B default prompt (Q1: lower bounds 1,714, 1,027 and 5,747 vs 265). GPT-6.2-sol gives 20 ideas per call and was clustered separately, so it cannot be compared directly with Qwen. A comparison should compare D at the same number of ideas, within a single clustering run. Idea quality is not judged here either: higher diversity does not mean better ideas.

## Files

- Data: `data/qwen_mech/` (20,000 calls each for Q1 and Q2), `data/gpt_mech/`.
- Scripts:
  - generation: `gen_mech.py`, `gpt_mech.py`;
  - diagnostics: `diagnose_mech.py`, `diagnose_ownz.py`, `diag_oracle_listz.py`;
  - scoring: `score_logprob_own.py`;
  - analysis and plotting: `gpt_mech_analyze.py`, `plot_mech.py`, `plot_gpt_mech.py`, `plot_ownz.py`.
- Figures:
  - `figures/mech_chapman.png`: Chapman and IPW for all designs;
  - `figures/mech_dependence.png`: overlap ratio as a function of budget;
  - `figures/mech_flatness_{q1,q2}_thr{08,12}_med.png`: flatness of each design;
  - `figures/ownz.png`: mechanism-matched Z;
  - `figures/gpt_mech.png`: GPT validation.
