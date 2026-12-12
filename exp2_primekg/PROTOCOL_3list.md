# Three-list CRC: extension plan (Experiment 2)

*Written under the earlier numbering, in which this was Experiment 3.*

Date: 2026-11-29. Not yet implemented; only the assumption checks that use the truth are done (§6).

## 0. Why a third list

With two lists, RotatE is underestimated by about 33%. Decomposing the error shows that most of it comes from violated assumptions, not from fitting (`scripts/diag_decompose.py`):

1. **List dependence.** Given the same Z, A and B are still positively correlated. The P(A|Z) that CRC infers is 0.78, but the actual value is only 0.58, so the capture probability π is overestimated.
2. **Structural zeros.** List A uses only papers from before 2004. A drug whose literature starts after 2004 has probability 0 of capture in A; such edges make up 19% of T.
3. **The evaluated model's hits are not independent of capture (Assumption 3).** Even with the best π that Z can give, fitted with the truth, RotatE is still underestimated by 22%.

With two lists, the model is just-identified, so dependence can be neither tested nor corrected. A third list does two things. First, it turns part of the dependence into an estimable quantity. Second, if its mechanism differs, it turns edges "missed by both" into observable edges.

## 1. Notation (as in the paper)

- Unit: candidate edge i, a drug–disease pair. The cluster is the drug, which corresponds to the note in the paper. Cross-fitting and the bootstrap both group by drug.
- Capture indicators: R_ji ∈ {0,1}, j = 1, 2, 3. Capture history R_i = (R_1i, R_2i, R_3i); observed I_i = 1{R_i ≠ 000}.
- Features Z_i; evaluated model g; h(Z_i, g). With h = 1{i ∈ g} we get the number of correct edges TP; with h = 1 we get the total number of true edges N.
- Observed-pattern probabilities: q_r(Z) = P(R = r | Z, I = 1), where r ranges over the 7 nonzero histories.
- Capture probability: π(Z) = P(I = 1 | Z).
- Target: ψ = E Σ_i h(Z_i, g). precision = TP/|g|, recall = TP/N.

## 2. Identifying assumptions (replacing the paper's Assumption 2: R_1 ⊥ R_2 | Z)

Two options, from Dulce Rubio & Kennedy (2024, arXiv 2407.03539). The paper's two-list setting is the special case K = 2.

**Assumption 2a: among the edges the third list misses, the other two lists are conditionally independent.** Choose a pair (j, k) and call the remaining list l.

  R_j ⊥ R_k | Z, R_l = 0

  1/π(Z) = 1 + q_{e_j}(Z) · q_{e_k}(Z) / q_{e_j+e_k}(Z)

For example, with j = A, k = C, l = B: 1/π = 1 + q_100 · q_001 / q_101.

- Intuition: the third list l splits the edges into two strata.
  - The edges l captures are all observed already, so nothing needs filling in.
  - Among the edges l misses, run two-list CRC with j and k.
- List l in effect acts as a covariate for "capture difficulty". It removes the head that both lists capture together, so j and k are more likely to be independent among the remaining edges.
- List l itself may be arbitrarily correlated with j and k, for example two LLMs reading the same abstracts, with OR about 100.

**Assumption 2b: no three-way interaction.**

  OR(R_j, R_k | Z, R_l = 1) = OR(R_j, R_k | Z, R_l = 0)

  1/π(Z) = 1 + q_100 q_010 q_001 q_111 / (q_110 q_101 q_011)

- Intuition: the stratum that l captures is fully observed, so the dependence between A and B in it can be estimated directly. 2b assumes the same dependence also holds in the stratum that l misses.
- So 2b does not assume that dependence is absent. It estimates the dependence and corrects for it. The pairwise dependence can be arbitrary.

**Shared properties**

- Both assumptions are just-identified: they place no restriction on the observed data, so the observed data cannot test them. We can rely only on three things:
  - tests with the truth in the evaluation world (§6);
  - arguments about mechanism in real applications;
  - sensitivity analysis (§3.6).
- Positivity: 2a needs only 3 cells to have probability above 0; 2b needs all 7 cells above 0.
- With K = 2: 1/π = 1 + q_10 q_01 / q_11 = q_1 q_2 / q_12, which is the paper's π.

**Assumption 3' (transfer): g ⊥ (R_1, R_2, R_3) | Z.**

- Its testable implication: among the observed edges, the distribution of g's hits over the 7 patterns equals the expected distribution. This is the 7-cell balance check.
- It cannot see the 000 cell.

## 3. Estimators

### 3.1 What needs training

- **The only new nuisance:** a 7-class pattern model q̂(r | Z).
  - Train it on the observed pool A∪B∪C, cross-fitted by drug (5 folds, repeated 5 times), as now.
  - The main model is multinomial logistic regression; gradient boosting serves as a robustness check.
- **Model-specific version:** q̂(r | Z, h_g), adding interactions of h with the MeSH category.
- **The real version also needs:** a list-error model p_true(r, Z), which requires an audit sample drawn from each of the 7 strata. Manual spot checks are not feasible for now, so we do only the ideal version first.
- **No retraining needed:** neither the evaluated models nor the probes need retraining.
  - If an LLM generates list C, it takes one vLLM generation run; if C comes from a trial registry, no GPU is needed.
  - In the ideal version C∩T ⊆ T, and all these edges already have probe scores.

### 3.2 Plug-in IPW

  ψ̂ = Σ_{I_i = 1} h(Z_i, g) / π̂(Z_i), where π̂ comes from plugging q̂ into the formulas of §2.

### 3.3 One-step (doubly robust) estimator: generalizing the paper's full weight

  ψ̂ = Σ_{I_i = 1} h(Z_i, g) · w(R_i, Z_i)

  w(r, Z) = 1 + (1/π̂(Z) − 1) · s_r · 1{r ∈ S} / q̂_r(Z)

**Assumption 2a, for (j, k | l = 0):** S = {e_j, e_k, e_j+e_k}, with signs s equal to +1, +1, −1 in that order.

| Capture history | Weight |
|---|---|
| Only in j | 1 + q_{e_k} / q_{e_j+e_k} |
| Only in k | 1 + q_{e_j} / q_{e_j+e_k} |
| In j and k, not in l | 1 − q_{e_j} q_{e_k} / q_{e_j+e_k}² |
| In l (R_l = 1) | 1 |

**Assumption 2b:** S is all 7 histories, s_r = (−1)^{|r|+1}.

**Notes**

- With K = 2, this weight equals the paper's (1/π)(R_1/q_1 + R_2/q_2 − R_1R_2/q_12) exactly. I checked the algebra term by term.
- It also agrees with the one-step estimator of Dulce Rubio & Kennedy (their eq. 13).
- The bias is a product of q̂ errors, so cross-fitting is required.
- The DocRED experiment and this experiment both had very large variance caused by negative weights. So we report both; when the denominator cells are small, IPW is primary.

### 3.4 Shared vs model-specific

- **Shared q̂(r | Z):** one π for all evaluated models. This is the paper's transfer claim. It needs Assumption 3'.
- **Model-specific q̂(r | Z, h):** no transfer, but it does not need Assumption 3'. It only needs 2a or 2b to hold among g's hits.
  - With two lists, this version failed, because it requires R_1 ⊥ R_2 | Z, h, which does not hold.
  - With three lists, we can choose an assumption that is more likely to hold.
  - The cost is a small sample: RotatE has only 120–260 observed hits.

### 3.5 Metrics

- precision = TP̂ / |g|; recall = TP̂ / N̂, where N̂ is ψ̂ with h = 1.

### 3.6 Sensitivity analysis

- Let α(Z) be the interaction term that is assumed to be 0:
  - in 2a, log OR(R_j, R_k | Z, R_l = 0);
  - in 2b, the three-way interaction.
- After relaxing it to a range:
  - 2a: 1/π_α = 1 + e^{α} (1/π̂ − 1);
  - 2b: 1/π_α = 1 + e^{−α} (1/π̂ − 1).
- Range:
  - in general, take |α| ≤ δ, which gives lower and upper bounds (Dulce Rubio & Kennedy, Sec. 5), and combine the intervals by Imbens–Manski;
  - in this case the lists are known to be positively correlated, so we can take only α ∈ [0, δ].
- Reference values for δ:
  - in the evaluation world, compute α directly with the truth (§6);
  - without the truth, under 2a, the observed OR(R_j, R_k | Z, R_l = 1) in "the stratum that l captures" can serve as the reference. That stratum is fully observed.

### 3.7 Inference

- Cluster bootstrap over drugs, 200 replicates, refitting q̂ each time, as now.
- Cluster-robust variance from the influence function is also an option.

### 3.8 Diagnostics without the truth

1. The 7-cell balance check for each evaluated model (tests Assumption 3').
2. Whether the estimates from the three versions of 2a (three choices of pair) and from 2b agree. Disagreement means at least one assumption fails.
3. Positivity: the minimum q̂ of the denominator cells, and the share that is truncated.
4. The difference from the two-list estimates.

## 4. List construction plan (designed around the identifying assumptions)

### 4.1 Design rules

Each rule maps directly to a condition in §2.

- **R1 Positivity: no structural zeros.**
  - For every class of true edges, each list must have a capture probability above 0. So the literature must be sampled at random (hash buckets by PMID), not cut off by year or entity. The year cut-off is exactly BXold's problem.
  - The cells used in the §2 formulas must hold enough edges at every Z. So the lists must overlap partly, and no list may be nearly a subset of another. MR is almost contained in LR, so the "only in MR" cell has only 45 edges.
- **R2 The identifying pair (j, k) comes from different information channels.** Ideally different documents and different extraction methods. Then their only common cause is how popular the edge is, and Z measures this (the literature volume of the drug and the disease, probes).
- **R3 The stratifying list l should absorb "popularity".** The more it correlates with popularity, the less heterogeneity remains among the edges l misses. LLM lists suit the role of l well.
- **R4 Z must not contain any pair-level count from a list's own source**, or positivity fails. For example, with a PubTator list, Z cannot contain PubTator counts; with a trial-registry list, Z cannot contain pair-level trial counts.
- **(The former R5 is deleted.)** Identification does not require any list to actually capture edges without literature. It only requires a capture probability above 0, which R1 already covers.
  - The side to watch is independence. Suppose edges with the same Z include a class whose capture probability is exactly 0 in both A and C (for example, edges with no literature, while A and C both look only at literature). Then, at that Z, A and C miss these edges together. This shows up as positive correlation and violates 2a and 2b.
  - So the real requirement falls on R2: the identifying pair of lists must not share a "hidden zero". That is, whether they capture an edge must not be decided jointly by one factor outside Z (such as whether the edge has any literature).

### 4.2 Concrete lists

| Role | List | Construction | Status |
|---|---|---|---|
| A (one of the identifying pair) | **BXh2**: PubTator3 treat relations, using only a random 1/4 of papers drawn by PMID hash | `scripts/build_bx_split.py`, no year cut-off | Built: covers 65% of T; BXh1, from 1/8 of papers, covers about 60% |
| B (stratifying list l) | **LR**: Llama-8B reading abstracts | Already available | Covers 40% |
| C (the other of the identifying pair) | **Trial registry**: "drug × condition" from ClinicalTrials.gov interventional trials, both coded in MeSH, no NLP needed | Needs a data pull; ask for consent first | Not built |
| Temporary stand-in for C | MR or QM | Already available | Violates R1's cell requirement (nearly nested in LR), and also violates R5 |

- **Main identifying assumption:** 2a, that is (A, C | B = 0): among the edges the LLM misses, PubTator extraction and the trial registry are independent given Z.
- **Sensitivity analysis:** the other two versions of 2a, 2b, and the δ interval.
- **Change to Z with the trial-registry list:** add drug-level and disease-level trial counts (R4 allows them, because they are not pair-level).
- **Pilot check** (`scripts/check_trials_pilot.py`): first pull 200 random drugs and check the following three conditions on the truth, with criteria fixed before seeing the results:
  - 2a: OR(A, C | Z, B = 0) within [0.67, 1.5];
  - 2b: absolute value of the three-way interaction ≤ 0.3;
  - positivity: the cells "only in C" and "in both A and C" (when B = 0) each hold at least 5% of the observed edges with B = 0.

  Pull all drugs only after the pilot passes.

### 4.3 Comparing candidates for the third list

The requirements are R1, R2 and R5.

| Candidate | Mechanism | Doable locally? | On item 3 |
|---|---|---|---|
| MR: Mistral-7B reading the same abstracts | Literature + LLM | Already available | Cannot cover it |
| QM: Qwen-7B from memory | LLM memory | Already available | Cannot cover it; its mechanism also overlaps with the evaluated LLMs |
| Trials registered on ClinicalTrials.gov (drug × condition, coded in MeSH) | Trial registry, independent of papers | Needs a data pull (ask for consent first) | Possibly: new drugs often register trials first and get papers later |
| Change A to a random half of papers by PMID, replacing the year cut-off | Literature | Recount PubTator locally | Removes the structural zero in item 2 |

## 5. Experimental steps

1. **Implementation (CPU):** write `scripts/run_crc3.py`, supporting a general number K of lists and including all estimators of §3.
   - First run A = BXold, B = LR, with C = MR and then C = QM, ideal version, 200 bootstrap replicates.
   - Compare with the two-list results, and decompose the error again as in `diag_decompose.py`.
2. **Remove the structural zero (CPU):** change A to a random half of papers by PMID and rerun step 1.
3. **Trial-registry list:** ask for consent first, then pull ClinicalTrials.gov data, build list C, and rerun.
4. **Real version:** once auditing is possible, estimate list precision in each of the 7 strata.

## 6. Assumption checks with the truth (done, `scripts/diag_three_list.py`)

A = BXold, B = LR, Z = base features + two probes, computed on T. Table entries are log OR (OR in parentheses); 0 means the assumption holds.

**C = MR**

| Pair (j, k) | Among edges with l = 0 | Among edges with l = 1 | Three-way interaction |
|---|---|---|---|
| A–B, l = MR | +0.64 (1.90) | +0.57 (1.78) | −0.07 |
| A–MR, l = LR | +0.11 (1.11) | +0.27 (1.31) | +0.17 |
| LR–MR, l = A | +4.57 (97) | +4.79 (120) | +0.21 |

- 2b (no three-way interaction) roughly holds.
- 2a roughly holds with (A, MR | LR = 0) (OR 1.11). It fails with (A, B | MR = 0) (OR 1.90).
- Positivity is weak: the 001 cell has only 45 edges, and the 101 cell only 68.

**C = QM**

| Pair (j, k) | Among edges with l = 0 | Among edges with l = 1 | Three-way interaction |
|---|---|---|---|
| A–B, l = QM | +1.18 (3.25) | +0.27 (1.31) | −0.91 |
| A–QM, l = LR | −0.02 (0.98) | −0.49 (0.61) | −0.47 |
| LR–QM, l = A | +2.19 (8.90) | +1.71 (5.52) | −0.48 |

- 2a holds with (A, QM | LR = 0) (OR 0.98).
- 2b fails (three-way interaction −0.5 to −0.9).

**Share of each evaluated model's correct edges that all three lists miss**

| Evaluated model | A, B only | Add MR | Add QM |
|---|---|---|---|
| Qwen-14B | 0.039 | 0.032 | 0.023 |
| Llama-8B | 0.040 | 0.032 | 0.028 |
| RotatE top 5 | 0.418 | 0.403 | 0.418 |
| RotatE top 25 | 0.370 | 0.356 | 0.361 |

Neither existing candidate covers RotatE's blind spot.

**Whether 2a (A–MR, LR = 0) holds among each evaluated model's own correct edges**

This is the assumption the model-specific version needs. Only the edges LR misses are counted. The four cells say whether A and MR each capture the edge (the 00 cell holds the edges all three lists miss).

| Evaluated model | 00 | Only in MR | Only in A | In both A and MR | OR(A, MR \| Z) |
|---|---|---|---|---|---|
| Qwen-14B | 67 | 15 | 181 | 19 | 1.26 |
| Llama-8B | 83 | 20 | 304 | 25 | 0.85 |
| RotatE top 25 | 147 | 6 | 81 | 5 | 0.53 |

- For the evaluated LLMs, this assumption roughly holds.
- For RotatE, the two key cells hold only 5–6 edges, too few to estimate from.
- So with MR as the third list, the model-specific three-list estimate is not feasible for RotatE.

## 7. Expectations (testable predictions)

1. **Once the shared π corrects the dependence, the evaluated LLMs will instead be overestimated.** MR with 2b, or 2a (A, MR | LR = 0), can correct the list dependence, so π is no longer overestimated across the board.
   - But with two lists, the +1% for the evaluated LLMs comes from two biases canceling. Once the dependence is fixed, the violation of Assumption 3' will show.
   - We expect that under the shared π the evaluated LLMs are overestimated by about 10%, and RotatE is still underestimated by about 20%.
2. **The model-specific three-list estimate may fix the evaluated LLMs.** It does not rely on Assumption 3'; the cost is high variance.
   - For RotatE with MR, the key cells hold only 5–6 edges, so it is not feasible.
   - It needs a list C that captures a sizable share of RotatE's hits.
3. **For the shared π to transfer to RotatE as well, we need a list C that covers the literature blind spot** (for example, a trial registry), or a Z that describes this blind spot.

## 8. Results with the existing lists (2026-11-29, ideal version, 200 drug bootstrap replicates)

- Run: `scripts/run_crc3.py --tag three_main`; results in `results/three_main_*`; figure: `results/figs/fig5_three_main.png`.
- Fixed settings: B is always LR; Z = base features + two probes.
- Columns:
  - "OR required by 2a": OR(A, C | Z, B = 0) computed on T; 1 means Assumption 2a holds.
  - "Key cells": among the edges B misses, the number captured only by C / the number captured by both A and C.
  - The true N is 8,184.
  - The LLM column is the mean absolute precision error of the 3 evaluated LLMs, in percentage points. The RotatE column is the mean relative error of the 3 RotatE models.

| A + C | OR required by 2a | Key cells | N: two lists / 2a / 2b | LLM: two lists / 2a / 2a model-specific / 2b / 2b model-specific | RotatE: two lists / 2a / 2a model-specific / 2b / 2b model-specific |
|---|---|---|---|---|---|
| PubTator≤2004 + MR | 1.11 | 45 / 68 | 6,126 / 6,933 / 8,627 | 0.9 / 5.7 / 1.5 / 15.6 / 8.8 | −35% / −25% / −23% / −15% / +6% |
| PubTator≤2004 + QM | 0.98 | 52 / 183 | 6,126 / 7,218 / 6,535 | 0.9 / 10.0 / 2.9 / 5.7 / 2.4 | −35% / −29% / −27% / −33% / −31% |
| Random 1/4 of papers + MR | 5.5 | 19 / 94 | 5,832 / 6,370 / 9,057 | 1.2 / 0.8 / 0.1 / 15.1 / 17.2 | −37% / −34% / −35% / −14% / −12% |
| Random 1/4 of papers + QM | 2.4 | 28 / 207 | 5,832 / 6,806 / 8,196 | 1.2 / 1.8 / 0.5 / 11.0 / 2.7 | −37% / −32% / −31% / −8% / −1% |
| Random 1/8 of papers + MR | 4.0 | 29 / 84 | 5,522 / 6,293 / 10,131 | 1.4 / 1.9 / 0.4 / 21.9 / 16.2 | −40% / −37% / −39% / −13% / −24% |
| Random 1/8 of papers + QM | 2.7 | 37 / 198 | 5,522 / 6,358 / 8,358 | 1.4 / 1.6 / 0.7 / 13.5 / 2.4 | −40% / −36% / −37% / −19% / −20% |

(In these settings, union scoring has an LLM error of 1.5–2.2 and a RotatE error of −38% to −42%. The one-step estimator diverges and gives a negative N in some settings, so the table does not list it.)

**Conclusions**

1. **Three lists do correct part of the list dependence.**
   - With two lists, N is underestimated by 25%–33%; under 2a, by 12%–23%.
   - Under 2b, it swings between −20% and +24%, which is unstable.
2. **The existing third lists violate construction rules R1 (key cells need enough edges) and R5 (the list must be able to capture edges without literature).**
   - The key cells hold only 19–52 edges; among RotatE's own hits, only 0–7.
   - Consequence one: the estimates are sensitive to the regularization strength. In the same setting, as the regularization parameter C goes from 0.05 to 5, N under 2a varies over 6,744–7,436, and N under 2b over 8,045–10,085.
   - Consequence two: the one-step estimator diverges.
   - Consequence three: the intervals are very wide. For RotatE top 25, for example, the 2b interval width reaches 49%–102% of the true value. So its "coverage" comes mostly from wide intervals and does not show accurate estimation.
3. **A shared π still cannot serve both kinds of evaluated models at once (Assumption 3').**
   - 2b, which makes RotatE accurate, overestimates the LLMs by 6–22 points.
   - Under 2a, which estimates the LLMs accurately, RotatE is still underestimated by 23%–40%.
   - This agrees with the conclusion of `diag_decompose.py`: the transfer failure is not a matter of the number of lists. Prediction 1 of §7 (once the dependence is corrected, the LLMs are overestimated) is confirmed in the settings with BXold as A.
4. **For the evaluated LLMs, "model-specific 2a" is best.**
   - MAE 0.1–2.9, with 3/3 coverage in most settings.
   - It helps RotatE very little.
5. **R1 and R2 trade off against each other.**
   - Building A from random papers removes the structural zero, but the dependence between A and the LLM reader grows stronger: the OR required by 2a rises from 1.0–1.1 to 2.4–5.5, because both use the same literature.
   - The 2004 cut-off happens to put A and the reader on literature from different eras. This satisfies R2 but violates R1.
6. **Overall verdict:** the estimators are implemented. Testing them on the existing lists shows that the bottleneck is list design, not the estimators. We need a list C that is not nested in the LLM lists and can capture edges without literature, for example a trial registry.

## 9. Pilot of the trial-registry list (2026-11-29, 200 random drugs)

- Data: ClinicalTrials.gov API v2, 43,258 interventional trials in total, stored locally in 13 MB (`work/trials/studies.jsonl`).
- Lists: CT uses all trials; CT2 uses only phase 2–4 trials.
- Check method: compact Z, 100 drug bootstrap replicates, 90% intervals.
- Conclusion: **failed; the remaining drugs were not pulled.**

| A | C | List C covers T | Share of C's true edges also in LR | 2a: OR(A, C \| Z, B = 0) | Three-way interaction (pair A–C) |
|---|---|---|---|---|---|
| Random 1/4 of papers (satisfies R1) | CT | 0.47 | 0.65 | 5.1 [2.8, 7.6] | −0.64 [−1.32, +0.14] |
| Random 1/4 of papers | CT2 | 0.45 | 0.67 | 4.8 [2.4, 7.0] | −0.61 [−1.36, +0.22] |
| PubTator≤2004 (violates R1) | CT | 0.47 | 0.65 | 1.8 [1.0, 3.2] | −1.9 [−2.7, −1.0] |
| PubTator≤2004 | CT2 | 0.45 | 0.67 | 1.3 [0.7, 2.3] | −1.7 [−2.5, −0.5] |

- **The other two versions of 2a also fail.**
  - (B, C | A = 0): OR 2.4–13;
  - (A, B | C = 0): OR 9–12.
  - The cell "captured only by C among the edges B misses" holds only 14–23 edges.
- **Positivity is better than with MR or QM.** About 1/3 of C's true edges are not in LR, but the key cells are still small.
- **Why they are not independent:** trials produce papers, and PubTator extracts relations from those papers. So there is a direct causal channel between A and C (trial → paper), not just "both favor popular edges". Z holds drug-level and disease-level features, which cannot cut this pair-level channel.
- **Why PubTator≤2004 looks nearly independent:** it violates positivity. New drugs after 2004 have trials but no early papers. This creates a negative correlation that happens to cancel the positive trial → paper correlation. This is not an independence one can rely on.

## 10. Full comparison with the existing lists (2026-11-29, `results/three_ll_*`, figure `fig6_three_ll_compare.png`)

- Setup: a new log-linear 2b estimator, `ll2b`. Main effects use the full Z; pairwise interactions use only 4 compact features; there are no three-way terms. It has far fewer parameters than the 7-class multinomial.
- A new truth check for 2b: in a single model, test the coefficient of the B×C term in logit P(A | B, C, Z).
- Aggregation: averaged over 6 list combinations, 100 drug bootstrap replicates.

| Estimator | N error | LLM error (percentage points) | LLM coverage | RotatE relative error | RotatE coverage | RotatE interval width |
|---|---|---|---|---|---|---|
| Union scoring | −32% | 1.8 | 15/18 | −39% | 0/18 | 26% |
| Two-list IPW (A, B) | −29% | 1.2 | 18/18 | −37% | 0/18 | 28% |
| Three-list 2a (A–C \| B missed), model-specific (pre-specified main estimator) | −19% | 1.0 | 14/18 | −32% | 4/18 | 45% |
| Three-list log-linear 2b, model-specific | −18% | 1.2 | 18/18 | −26% | 8/18 | 46% |
| Three-list multinomial 2b, model-specific | −1% | 8.3 | 0/18 | −14% | 17/18 | 121% |
| Three-list multinomial 2b, shared π | +4% | 13.8 | 0/18 | −17% | 16/18 | 80% |

**Truth checks**
- 2a holds only when A = PubTator≤2004 (OR 1.11, 0.98). With random papers as A, the OR is 2.4–5.5, and 2a fails.
- 2b fails in all 6 combinations: the three-way interaction is −0.7 to −1.65.

**Conclusions**

1. **Three lists improve the estimates, but only to a limited extent.**
   - The underestimate of N drops from 29% to 18%–19%.
   - The error for the evaluated LLMs is unchanged, at about 1 point. With log-linear 2b, coverage is still 18/18.
   - RotatE improves from −37% to −26% (log-linear 2b) or −32% (2a), and is still clearly underestimated.
2. **Multinomial 2b brings N and RotatE closer to the truth, but it is unusable.**
   - Its identifying assumption fails the truth check;
   - the evaluated LLMs are overestimated by 8–14 points;
   - the interval width reaches 80%–121% of the true value.
   - Its closeness to the truth is a chance result of very small key cells, not a fix by the method itself.
3. **The bottleneck is still the lists:** all three existing lists rely on the literature or on LLM knowledge. They satisfy neither 2a (when A satisfies positivity) nor 2b. All the three-list framework can do is replace "the two lists are assumed independent" with a weaker assumption that fails just the same.

## 11. Improving Z: splitting the literature in two (2026-11-29, quick test, no bootstrap)

**Method**
- Split the papers into 8 buckets by PMID hash:
  - list A uses only buckets 0–1 (BXh2) or bucket 0 (BXh1);
  - the number of treat papers in buckets 4–7 (pair-level, log-transformed, plus an indicator of whether it is above 0) becomes a new feature in Z.
- The two sets of papers do not overlap, so the new feature determines no list and does not violate positivity. It directly measures "how much literature this drug–disease pair has", which is the hidden factor that all earlier lists depended on together.
- Run: `scripts/run_crc3.py --heldout-lit`.

**Comparison: drug–target–disease-gene overlap features do not help.** Their AUC for RotatE hits is 0.47, and adding them to Z leaves the error unchanged (`scripts/graph_feats.py`).

**Two lists (A = random 1/4 of papers, B = LR), checked with the truth**

| Z | OR(A, B \| Z) | N error | With the best π Z can give: evaluated LLMs / RotatE |
|---|---|---|---|
| Original Z | 11.8 | −29% | +11% ~ +20% / −18% ~ −21% |
| Add the other half of the literature | 2.5 | −19% | +5% / −1% ~ −6% |

- Assumption 3 roughly holds again for RotatE: with the best π Z can give, the error is only −1% to −6%.
- Actual two-list IPW estimates: 0.1–0.5 points for the evaluated LLMs; −26% (random 1/4 of papers) and −20% (random 1/8 of papers) for RotatE. Without the new feature, they are −37% and −40%.

**Three lists (same new Z)**

| A + C | OR required by 2a | Three-way interaction | Two-list IPW: LLM / RotatE | Log-linear 2b, model-specific: LLM / RotatE |
|---|---|---|---|---|
| Random 1/4 of papers + QM | 1.23 | −1.05 | 0.2 / −26% | 0.8 / **−11%** |
| Random 1/8 of papers + QM | 1.13 | −0.53 | 0.5 / −20% | 1.2 / **−13%** |
| Random 1/4 of papers + MR | 2.1 | −0.53 | 0.1 / −26% | 1.0 / −30% |
| Random 1/8 of papers + MR | 1.27 | +0.17 | 0.5 / −20% | 1.0 / −29% |

**Conclusions**
- Improving Z has a larger effect than improving the lists.
- With QM as C, 2a holds under the new Z. Three-list log-linear 2b brings RotatE to about −12%, while the evaluated LLMs stay at about 1 point.
