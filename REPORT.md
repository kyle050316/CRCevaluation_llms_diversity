# Transferable model evaluation with capture–recapture: report on three experiments

*December 2026. This report covers the three experiments of the write-up "Transferable Model Evaluation".
Experiment 1 (CoDEx-M) is in [`exp1_codex_m/`](exp1_codex_m/), Experiment 2 (PrimeKG drug indications) in
[`exp2_primekg/`](exp2_primekg/), and Experiment 3 (distinct ideas of language models) in the repository root.
Every number below is computed by the code in this repository; file names point to the source of each number.*

## Main findings

1. **One capture-probability model can evaluate many models.** On CoDEx-M, a single π̂(Z) fitted from two verified
   lists estimates the precision of eight knowledge-graph models with a mean absolute error of 0.9 points. All eight
   95% intervals cover the truth, and the ranking is exact. Chapman, stratified Chapman and the naive (union)
   estimator are 7–19 points low.
2. **The lists must come from different mechanisms, and the covariates must measure what drives both.**
   - Two LLM lists are strongly dependent: the odds ratio given Z reaches 159, and CRC then stays near the naive
     estimate.
   - A rule list mined from the training graph, paired with the LLM lists, has an odds ratio of 1.3–1.7.
   - On PrimeKG, a covariate that counts papers outside the lists' sources cuts the odds ratio from 23 to 2.7.
3. **CRC cannot recover what a model finds and no list sees, unless Z describes it.** RotatE on PrimeKG finds
   indications that both literature-based lists miss. Its precision is underestimated by 38–39% without the
   popularity covariate and by 22.5% with it. The intervals then cover, but they are wide.
4. **Intervals need a cluster bootstrap that refits π̂.**
   - On CoDEx-M the bootstrap standard error is about twice the linearized one.
   - Over 100 random halves of the data, the bootstrap intervals cover the truth in 93–94% of cases, and the
     linearized intervals in 77–82%.
   - On PrimeKG, resampling drugs and diseases independently widens the intervals by a factor of 1.7–2.
5. **IPW beats the full (doubly robust) weight in practice.** The full weight is negative for many doubly captured
   facts when one list is small. Its intervals become 2–5 times wider, or unusable.
6. **For idea counts, more lists help extrapolation but not the total.**
   - Splitting a model's calls into five or ten lists predicts the number of distinct ideas in twice as many calls
     within 3%.
   - The total number of ideas a model can produce has only a lower bound.
   - GPT-6.2-sol produces 2.5 times as many distinct ideas as Claude Opus 5.5 on the same question. An estimated 36%
     of Opus's ideas also come from GPT-6.2-sol, but only 14% of GPT-6.2-sol's from Opus.

## 1. Method

### 1.1 Problem

A model g outputs facts (Experiments 1–2) or ideas (Experiment 3). We want its precision, the share of its
outputs that are true, and its recall, the share of all true facts that it outputs. Verifying every output is
expensive, and the set of all true facts is unknown.

Two or more *lists* each find some of the true facts. Each list is verified, so it holds true facts only. A fact
on no list is invisible. Capture–recapture (CRC) uses the overlap of the lists to estimate how many true facts all
lists missed, and gives each observed fact a weight w: the number of true facts it stands for.

- **True positives:** TP̂ is the sum of w over the observed facts that g outputs.
- **Total true facts:** N̂ is the sum of w over all observed facts.
- **Precision and recall:** precision = TP̂ / |g| and recall = TP̂ / N̂.

### 1.2 Estimators

| Estimator | Weight w of an observed fact |
|---|---|
| Naive (union) | 1: the union of the lists is treated as complete |
| Chapman | N̂_Chapman / n_obs: one capture probability for all facts |
| Stratified Chapman | Chapman within strata (relation, disease category) |
| CRC-IPW | 1 / π̂(Z), with π̂(Z) = ŝ11 / (ŝ11 + ŝ10 · ŝ01) |
| CRC full weight | (R1/q̂1 + R2/q̂2 − R1R2/q̂12) / π̂(Z): the two-list efficient influence function (Das, Kennedy & Jewell) |
| Per-Z fallback | Full weight, replaced by IPW where it would be negative |

- **Pattern model.** ŝ10, ŝ01 and ŝ11 are the probabilities of the three observed capture patterns (list 1 only,
  list 2 only, both). They come from a multinomial logistic regression on the covariates Z.
- **Covariates.** Z uses no truth and must not decide whether a list contains a fact.
- **Cross-fitting.** π̂ is cross-fitted over clusters (head entities, drugs) and bounded below by ε: 0.02 in
  Experiment 1, 0.05 in Experiment 2.
- **One π̂ for every model.** π̂ is fitted once from the lists and used for every model g. This is what makes the
  evaluation transferable.

### 1.3 Assumptions

- **Assumption 2 (list independence).** Among true facts, R1 and R2 are independent given Z. When this fails
  with positive dependence, π̂ is too high and N̂ is too low.
- **Assumption 3 (no selection on g).** Given Z, whether a list captures a true fact does not depend on whether g
  outputs it. If g's true positives are captured less often than other facts with the same Z, CRC underestimates
  g's precision.
- **Positivity.** Every true fact has a positive probability to be on each list.

### 1.4 Intervals and evaluation

- **Bootstrap.** Intervals are percentile bootstrap intervals that resample clusters and refit π̂ in every
  replicate. In Experiment 2, drugs and disease categories are resampled independently (pigeonhole bootstrap).
- **Truth.** All three experiments have complete truth: CoDEx-M labels, PrimeKG indications, and reference pools of
  thousands of model calls. So every estimate is checked against the true value. Diagnostics that use the truth are
  marked as such.

## 2. Experiment 1: CoDEx-M triple classification

Folder [`exp1_codex_m/`](exp1_codex_m/).

### 2.1 Setup

- **Data.** CoDEx-M's test pool has 10,311 true triples and 10,311 hard negatives over 8,952 head entities.
- **Models.**
  - The main model g is ComplEx with the checkpoint of Chen et al. (2021); its true precision is 82.9%.
  - Seven more models were trained with PyKEEN, because the official CoDEx checkpoints are no longer downloadable.
- **Lists.** Each list answers (h, r) queries without seeing the candidates; answers are linked and verified.
  - List 1 is the union of six LLM lists: Qwen2.5-7B and Llama-3.1-8B, each with the Wikipedia introduction of h
    plus its own knowledge (I+K), the introduction only (I), or memory only (M).
  - List 2 nominates tails by rules mined from the training graph.
- **Covariates.**
  - The *base* Z describes the relation, the entities and the introduction of h.
  - The *enriched* Z adds the score of g, Wikidata popularity, and LLM scores. The LLM scores are the Qwen and Llama
    log-probability of generating the tail and their Yes/No judgement of the triple.

### 2.2 Which lists?

Table 1. Pairs of lists. Capture patterns are in % of the observed true facts. OR is the odds ratio of R1 and R2
given Z among true facts. "Captured" is the % of true facts on a list, actual and as implied by CRC-IPW. The last
two columns give the precision of g in %; the truth is 82.9. OR and actual capture use the truth.
(`results/natural_main_summary.csv`, `results/figs/zeval_*`)

| List 1 | List 2 | (1,0) | (0,1) | (1,1) | OR | Captured: actual | Captured: CRC | Naive | CRC-IPW |
|---|---|---|---|---|---|---|---|---|---|
| Qwen (I) | Qwen (I+K) | 1.9 | 20.0 | 78.1 | 158.8 | 40.7 | 98.9 | 35.7 | 36.1 |
| Qwen (I) | Llama (M) | 8.8 | 47.1 | 44.1 | 2.8 | 61.6 | 84.2 | 53.5 | 62.3 |
| Qwen (I+K) | Rules | 52.7 | 22.1 | 25.2 | 1.5 | 51.3 | 59.8 | 45.7 | 76.7 |
| Six LLM lists | Rules | 67.5 | 6.5 | 26.0 | 1.7 | 74.6 | 81.3 | 64.4 | 79.0 |
| Six LLM lists | Rules, enriched Z | 67.5 | 6.5 | 26.0 | 1.3 | 74.6 | 74.8 | 64.4 | 83.5 |

**Two LLM lists fail.**
- Across pairs of LLM lists, the odds ratio given Z is 2.8–159, and the CRC estimates are 36–62% against a truth
  of 82.9%.
- Both lists favor the same popular, well-documented facts. So the overlap looks large, π̂ is close to 1, and CRC
  adds almost nothing to the naive count.

**The rule list works.** It draws on a different mechanism, the graph's own regularities, and is only weakly
dependent on the LLM lists.

**The enriched Z closes the gap.**
- The LLM scores measure how likely the LLMs of list 1 are to propose a fact. With them, the implied capture rate
  matches the actual one (74.8% vs 74.6%), and g's precision is estimated at 83.5%.
- The pattern model is already well calibrated with the base Z (expected calibration error about 0.01 on the
  observed patterns). The improvement comes from information, not from a more flexible model. On the Qwen (I) +
  Qwen (M) pair, gradient boosting on the base Z gives 48.7%, the same as logistic regression (48.8%). Adding
  fact-level information (whether the other lists propose the fact) raises it to 64.8% (`results/figs/z_enrich_*`).
- Entity-level features help little. Fact-level features (LLM scores, g's score) help most.
- `results/figs/pi_check_*` checks the calibration of π̂ against the truth. `results/figs/zeval_*` adds covariate
  groups one at a time.

For the main pair, the capture counts among all 10,311 true facts are: both lists 2,001, list 1 only 5,190, list 2
only 500, neither 2,620. The estimates of the 2,620 facts both lists missed are:

| Estimator | Estimate of the 2,620 missed facts |
|---|---|
| Chapman | 1,296 |
| Stratified Chapman | 1,407 |
| CRC, base Z | 1,770 |
| CRC, enriched Z | 2,577 |

### 2.3 One π̂ for eight models (check A)

Table 2. Precision (%) of eight models from one shared π̂. The interval is the 95% cluster-bootstrap interval of
CRC-IPW with the enriched Z. "Refit" refits π̂ for each model with its output indicator in Z.
(`results/ab_results.json`, `results/figs/ab_A.png`, `results/figs/paper/exp1_models.png`)

| Model | Test MRR | Truth | Naive | Stratified Chapman | CRC-IPW, base Z | CRC-IPW, enriched Z | Refit |
|---|---|---|---|---|---|---|---|
| RESCAL | 0.245 | 78.0 | 58.5 | 70.5 | 72.8 | 79.3 [75.1, 88.0] | 76.7 |
| DistMult | 0.255 | 78.8 | 59.6 | 71.4 | 73.5 | 79.5 [75.1, 87.6] | 77.1 |
| TuckER | 0.212 | 79.1 | 58.5 | 71.1 | 73.4 | 79.8 [74.9, 87.8] | 78.7 |
| TransE | 0.295 | 79.6 | 61.1 | 72.6 | 75.2 | 80.9 [76.8, 88.9] | 78.7 |
| RotatE | 0.326 | 82.1 | 63.3 | 75.2 | 77.9 | 82.9 [79.0, 90.3] | 80.9 |
| ComplEx | 0.317 | 82.4 | 63.9 | 75.9 | 78.1 | 83.0 [79.0, 89.7] | 79.3 |
| ComplEx (main g) | — | 82.9 | 64.4 | 76.5 | 78.9 | 83.5 [79.7, 90.9] | 80.6 |
| ConvE | 0.291 | 83.3 | 64.4 | 76.7 | 79.1 | 84.7 [80.1, 92.0] | 81.2 |
| **Mean absolute error** | | | 19.0 | 7.0 | 4.6 | **0.9** | 1.6 |
| **Intervals covering** | | | 0/8 | 0/8 | 0/8 | **8/8** | |
| **Kendall τ** | | | 0.86 | 0.93 | 0.93 | **1.00** | 0.79 |

**Precision.**
- Chapman errs by 8.6 points on average, the full weight by 4.4 and the per-Z fallback by 1.5.
- The enriched-Z estimate is slightly high for every model (+0.9 on average). Its intervals are skewed upward.
- Refitting π̂ for each model is worse than sharing it: it is low by 1.6 points. The likely cause is that fitting on
  fewer facts regularizes π̂ more strongly and flattens it.

**Recall.**
- CRC-IPW with the enriched Z errs by 1.1 points, and all 8 intervals cover.
- The base Z errs by 2.2 points (1/8 cover) and stratified Chapman by 2.7 points (1/8 cover).

**Accuracy** (on the full pool, which also needs the negatives) is the one metric where the base Z is closer: 0.57
points against 1.05. The errors in precision and recall partly cancel there.

### 2.4 Can the intervals be trusted? (check B)

The head entities were split at random into halves 100 times. Each half has its own truth. Inside each half, 60
bootstrap replicates refit π̂. (`scripts/boot_fit.py`, `results/ab_results.json`, `results/figs/ab_B.png`)

| Estimator | Precision of g on all data, 95% bootstrap interval | Bias on halves | Bootstrap interval coverage | Linearized interval coverage |
|---|---|---|---|---|
| CRC-IPW, enriched Z | 83.5 [79.7, 90.9] | +1.1 (g), +1.5 (7 models) | 94% (g), 93% (7 models) | 82%, 77% |
| Per-Z fallback, enriched Z | 84.1 [79.8, 91.1] | +1.3 | 94%, 92% | 82%, 76% |
| CRC-IPW, base Z | 78.9 [76.7, 82.6] | −3.6 | 66%, 53% | 12%, 9% |
| Stratified Chapman | 76.5 [74.6, 79.5] | −6.5 | 4%, 2% | — |
| Chapman | 75.3 [73.6, 77.1] | −7.6 | 0% | — |

- **Why the linearized interval is too narrow.** The bootstrap standard error (2.84) is about twice the linearized
  one (1.35), which treats π̂ as known. Estimating π̂ accounts for about three quarters of the variance.
- **One π̂ across 17 thresholds.** The same π̂ also evaluates g at 17 shifted thresholds. The enriched-Z bootstrap
  band contains the true precision curve at every threshold, while the base-Z band lies below it from the middle
  thresholds on (`ab_B.png`, panel b).
- **The full weight is unusable here.** Its bootstrap standard error explodes, because list 2 is small and many
  doubly captured facts get negative weights.

### 2.5 Simulation on the real truth set

Lists were generated on the real 10,311 true facts under six mechanisms, with g fixed; there are 500 replicates per
mechanism. Bias is in precision points. (`scripts/sim.py`, `results/sim_main_500_summary.csv`)

| Mechanism | Naive | Chapman | IPW | Full weight | Full weight → IPW per Z | Full weight → IPW per item | IPW, true π |
|---|---|---|---|---|---|---|---|
| Uniform capture | −13.0 | 0.0 | +0.1 | −0.1 | −0.1 | −0.1 | 0.0 |
| Capture depends on Z | −12.5 | −0.6 | 0.0 | −0.3 | 0.0 | +7.2 | 0.0 |
| Lists dependent given Z | −15.0 | −6.5 | −7.5 | −7.8 | −7.6 | −6.1 | 0.0 |
| g's hits captured differently (Assumption 3 fails) | −10.3 | +0.4 | +1.1 | −0.5 | +0.9 | +7.9 | 0.0 |
| Low capture | −33.7 | −3.3 | +0.2 | −1.5 | +0.2 | +36.4 | 0.0 |
| Misspecified pattern model | −12.2 | +0.2 | 0.0 | −0.2 | 0.0 | +6.2 | 0.0 |

- **No weight fixes dependence given Z.** When the lists are dependent given Z, every estimator fails by the same
  amount. Better covariates, not a better weight, are the remedy.
- **Fall back per Z, never per item.** Replacing a negative full weight by IPW within each Z is harmless. Doing it
  item by item is badly biased.
- **Linearized intervals under-cover.** With the linearized interval, IPW covers 93–96% when the assumptions hold,
  but 63% at low capture and 58% when Assumption 3 fails. The full weight still covers 92–95% there. This led to the
  bootstrap of section 2.4.

### 2.6 When the lists choose the questions (design B)

In the main design, g answers every (h, r) question in the test set. In "design B", g answers only the questions
that some list covers, which is what happens if the lists define the evaluation set.
(`scripts/question_crc.py`, `scripts/question_loglin.py`, `scripts/recall_design_b.py`,
`results/question_crc_b200.json`)

- **Covered questions are easy.** Lists cover 53.8% of the (h, r) questions. The true precision is 97.2% on covered
  questions and 50.9% on uncovered ones, so the uncorrected estimate is 120.6% against the full-design truth of
  82.9%.
- **A question-level CRC removes only part of the bias.**
  - It gives 103.5% with two lists, and 97.2% with a seven-list log-linear model.
  - The reason: 3,923 questions have no true answer at all, and no list can cover them. 83–87% of each model's false
    positives sit there, because CoDEx-M puts 93% of its hard negatives in such queries.
- **Recall is the same under both designs.** CRC recall is 80.1% against 79.4%. It estimates the recall the model
  would have if every question were asked.

**Lesson.** The question set must be fixed independently of the lists.

### 2.7 One human list and one AI list (a reformulation check)

A reformulation was proposed with one human list and one AI list. The AI finds individuals and scores them; its
labels can be wrong.
- Assumption 1: A ⊥ H | Y.
- Assumption 2: Y ⊥ H | (f, A = 1), where f is the AI score.

This was checked on the labelled CoDEx pool. (`scripts/human_ai*.py`, `results/human_ai/`)

**The derivation is correct.** The model is just identified: there are as many unknowns as observable cells. So the
two assumptions cannot be tested from the observed groups.

**Simulation** (relative bias of the number of true items N1):

| Scenario | Bias of N1 |
|---|---|
| Both assumptions hold | +0.8% (−0.15% with 60 score bins) |
| The AI finds by thresholding the same evidence that drives the human (Assumption 1 fails) | −16% |
| The same, with stratification on a shared covariate | −0.2% |
| The human sees more than the AI score (Assumption 2 fails) | +14% |
| The human list holds positives only | +50% |

**On CoDEx-M.** The AI is the merged LLM list with the Llama judgement as its score; the human is the rule list.
- Assumption 1 fails: the odds ratio is 2.0 among true items and 2.7 among false items.
- The estimate of N1 is 10.7% low.
- Adding Z helps only when π̂ comes from the symmetric pattern model.
- Negatives cannot be recovered at all (−57% to −62%).

The recommended design separates the two human roles:
- an independent, blind human search, which estimates the AI's capture rate;
- an audit of the AI's list, stratified by its score, which makes Assumption 2 hold by construction.

### 2.8 Limitations

- **List verification uses the labels.** It stands in for a human check of each list entry, which is cheap
  compared with exhaustive annotation, but it is not free.
- **Retrained models.** The seven extra models were retrained (test MRR 0.21–0.33, below published values for
  TuckER), so they differ from the published checkpoints. The experiment needs the models to differ, not to match
  published scores.
- **The point estimate drifts upward.** The enriched-Z estimate is about 1 point high and 1–1.5 points high on
  halves of the data.

## 3. Experiment 2: PrimeKG drug indications

Folder [`exp2_primekg/`](exp2_primekg/). The design went through three stages (see the folder README). This section
reports the final design with the latest preprocessing (v2), and summarizes the earlier stages.

### 3.1 Setup

- **Truth T.** 8,184 (drug, disease category) indication pairs over 1,681 drugs, from PrimeKG. Diseases are rolled
  up to depth 4 of the MeSH tree. A cluster is a drug.
- **Models.**
  - Three LLMs answer from memory: Q14 (Qwen2.5-14B, approved indications), Q14W (Qwen2.5-14B, all uses) and L8M
    (Llama-3.1-8B, approved indications). Their true precision is 62.6–70.0%.
  - RotatE is trained without the indications of 302 held-out drugs and outputs its top 5, 10 or 25 diseases per
    drug (KR5, KR10, KR25). Its true precision is 4.4–8.3%.
- **Lists.**
  - List 1 holds the "treat" relations PubTator3 extracts with BioREx from a random quarter (or eighth) of PubMed,
    selected by a hash of the PubMed id.
  - List 2: Llama-3.1-8B reads the 20 most relevant abstracts per drug.
- **Covariates.**
  - *Base:* 35 database and literature counts and MeSH indicators.
  - *LLM scores:* Yes/No log-odds of Qwen2.5-7B and Llama-3.1-8B.
  - *Popularity:* the number of papers outside list 1's part of PubMed in which PubTator3 annotates the pair.

### 3.2 Main results

Table 3. Relative error of precision (%), averaged over three models and two versions of list 1 (1/4 and 1/8 of
PubMed). Cover is the number of six 95% two-way bootstrap intervals that cover the truth. Width is the interval
width in % of the true precision. "Captured" is the % of T implied as captured (actual 69 and 65).
(`exp2_primekg/results/two_v2_summary.csv`, `exp2_primekg/figures/tab_exp2_main.tex`)

| Estimator | Z | LLMs: error | LLMs: cover | LLMs: width | RotatE: error | RotatE: cover | RotatE: width | Captured |
|---|---|---|---|---|---|---|---|---|
| Naive | — | −3.1 | 6/6 | 14 | −39.2 | 0/6 | 41 | 100 / 100 |
| Chapman | — | +2.2 | 6/6 | 15 | −35.9 | 0/6 | 44 | 95 / 94 |
| Stratified Chapman | — | +2.3 | 6/6 | 15 | −35.7 | 0/6 | 45 | 95 / 94 |
| CRC-IPW | base | −1.7 | 6/6 | 14 | −38.4 | 0/6 | 42 | 98 / 98 |
| CRC-IPW | + LLM scores | −2.0 | 6/6 | 14 | −38.2 | 0/6 | 43 | 98 / 96 |
| CRC-IPW | + popularity | **+0.1** | 6/6 | 20 | **−22.5** | **6/6** | 86 | 81 / 70 |
| CRC-IPW | + both | +0.3 | 6/6 | 21 | −22.8 | 6/6 | 88 | 82 / 71 |
| Full weight | base | −3.2 | 6/6 | 19 | −38.0 | 0/6 | 45 | 98 / 97 |
| Full weight | + popularity | +4.1 | 6/6 | 126 | −16.1 | 6/6 | 174 | 85 / 68 |
| CRC-IPW, π̂ refit per model | base | −2.9 | 6/6 | 14 | −38.3 | 0/6 | 43 | 98 / 97 |
| CRC-IPW, π̂ refit per model | + popularity | −1.1 | 6/6 | 19 | −21.3 | 6/6 | 90 | 82 / 71 |

Table 4. Precision (%) per model with list 1 from a quarter of PubMed. The interval is the 95% two-way bootstrap
interval for CRC-IPW with popularity.

| Model | Truth | Naive | CRC-IPW, base Z | CRC-IPW, + popularity | 95% interval |
|---|---|---|---|---|---|
| Q14 | 70.0 | 68.3 | 69.1 | 69.6 | 64.5–77.1 |
| Q14W | 62.6 | 60.9 | 61.6 | 62.7 | 57.3–72.0 |
| L8M | 64.2 | 62.2 | 63.0 | 63.8 | 59.1–72.4 |
| KR5 | 8.3 | 5.0 | 5.1 | 5.8 | 3.9–9.4 |
| KR10 | 6.5 | 4.1 | 4.1 | 5.1 | 3.3–9.3 |
| KR25 | 4.4 | 2.9 | 2.9 | 3.6 | 2.5–6.2 |

- **LLMs: accurate, but the naive estimate is already close.** With popularity, CRC-IPW is within 0.5 points for
  every LLM. The naive estimate is only about 3% low, because at least 97% of the LLMs' correct pairs are on a list.
  So CRC adds little for these models.
- **RotatE: still underestimated.** It is 19–33% low even with popularity. The intervals cover, but their width is
  close to the true value.
- **The ranking is right everywhere.** For the LLMs, Q14 > L8M > Q14W; for RotatE, KR5 > KR10 > KR25.
- **Recall is overestimated.** With popularity, N̂ is 6,990 (1/4 of PubMed) and 7,541 (1/8) against 8,184. So LLM
  recall is overestimated by about 17% and 9%.

### 3.3 Why RotatE is underestimated

- **Without popularity, π̂ is far too high.** Both lists draw on the literature, so a pair described in many papers
  tends to be on both. The base Z does not measure this.
  - Given the base Z, the odds ratio of the two lists over T is 23.
  - π̂ averages 0.95–0.96 over RotatE's correct pairs, but only 60–64% of them are captured
    (`figures/exp2_pi_forest.png`, panel b).
- **Popularity fixes most of it.** It lowers the odds ratio to 2.7, and π̂ then follows the capture rate (panel a).
- **Two problems remain.**
  - The remaining odds ratio of 2.7 still makes π̂ too high.
  - RotatE's correct pairs are captured less often than other pairs with the same Z, so Assumption 3 fails. Even the
    capture probability fitted on all of T underestimates RotatE's true positives by 7–10%.
- **The LLM scores change almost nothing.** Database and literature counts are enough for Z.
- **The full weight is less biased for RotatE (−16%), but its intervals are 2–5 times as wide.**

### 3.4 Earlier stages

Full details are in `exp2_primekg/REPORT.md` and `exp2_primekg/PROTOCOL_3list.md`.

**Stage 1: lists from pre-2004 PubTator and an LLM reading abstracts** (`results/main_*`).
- **Literature-based pairs.** With LLM probes in Z, shared IPW is within 0.9–1.4 points for the LLMs, and the
  intervals cover 3/3. The naive estimate is 2.5–3.2 points low.
- **Same mechanism.** Two LLMs reading the same abstracts give an odds ratio of about 52. CRC then reduces to the
  naive count.
- **A memory-based LLM list.** Pairing with an LLM that lists from memory, as the evaluated LLMs do, violates
  Assumption 3. Shared weights then overestimate by 9–20 points.
- **A date cut-off breaks positivity.** Cutting PubTator at 2004 gives drugs approved later a capture probability of
  0. This is why the final design samples papers at random.

**Stage 2: three lists and the other half of the literature in Z** (`results/three_*`, `results/lit_*`).
- **Z mattered more than a third list.** Adding the pair's paper count in the other half of PubMed:
  - cut the odds ratio from 11.8 to 2.5;
  - cut the underestimate of N from 31% to 13%;
  - cut RotatE's error from −39% to −23%.
- **A third list helps only from a different mechanism.** A third list from Qwen's memory, with a log-linear model
  without a three-way term, brought RotatE to −11% to −13%, with 6/6 coverage but wider intervals.
- **Rejected third lists.** A third list from Mistral is nearly nested in list 2 and did not help. A trial-registry
  list was rejected, because trials cause papers (OR given Z ≈ 5).
- **Intervals.** Two-way bootstrap intervals are 1.7–2 times as wide as drug-level ones. They are the ones reported.

**Unverified lists.** If the lists are not verified first, every estimator is off by 20–90 points: most entries of
literature and LLM lists are not approved indications.

### 3.5 Preprocessing fixes (v1 → v2)

- **Drug ids.** Three drugs got the MeSH ids that PubTator3 uses.
- **Whole abstracts.** List 2 now reads whole abstracts.
- **Effect.** The paper's table changes by at most 0.6 points, except the full-weight rows
  (`scripts/compare_v1_v2.py`).
- **A gap nothing can fix.** 78 drugs, mostly proteins and peptides, have no PubTator3 entity at all. Their 258 true
  pairs (3.2% of T) can never be on list 1.

### 3.6 Limitations

- **Verified lists.** As in Experiment 1, the lists are verified, so only their true pairs are kept.
- **Question set and filtering.**
  - The question set (drugs with at least one indication) is defined from the truth.
  - The models' outputs are filtered to the disease universe. This inflates LLM precision by about 6 points but
    leaves the relative errors unchanged.
- **Discovery-type models remain the hard case.** Their correct finds are exactly what literature-based lists miss.

## 4. Experiment 3: distinct ideas of language models

Repository root: `scripts/`, `data/`, `figures/`, `docs/`. Detailed reports:
[`REPORT_list_design.md`](REPORT_list_design.md) and [`REPORT_claude_vs_gpt.md`](REPORT_claude_vs_gpt.md).

### 4.1 Setup

- **Questions.** Q1 asks for uses of an LLM. Q2 asks why an LLM solves some reasoning problems but fails on others
  that look equally hard to humans.
- **Calls.**
  - Qwen3-4B gives one idea per call, with 8,000 calls per question.
  - GPT-6.2-sol and Claude Opus 5.5 give 20 ideas per call on Q1, with 600 calls each.
- **Idea types.** Each idea is rewritten as one sentence and embedded with bge-m3. The embeddings are clustered by
  average linkage on cosine distance, and the clusters are the idea types.
  - The cut is 0.08 for Qwen3-4B and 0.20 for the joint clustering of the two API models.
  - The two API models word the same idea 0.12–0.27 apart.
- **CRC setup.** A unit is an idea type, and N is the number of types a model can produce.
  - The B calls of a run are split into lists of consecutive calls.
  - Calls are independent, so the lists are independent given the type. Assumption 2 holds if Z captures how the
    per-call probability varies across types.
  - With more than two lists, π̂ follows Dulce Rubio & Kennedy (2024).
- **Covariates.** Z is computed from one random item per type, so it does not depend on how often the type was
  produced. It holds the item's Qwen3-4B log-probability and its similarity to nine high-probability answers.
- **Evaluation.** 200 sub-runs per budget redraw B calls, with replacement, from the pool of real calls.

### 4.2 Results

**The total number of ideas has only a lower bound.**
- Two-list estimates of N stay below N and rise with the budget. At B = 3,200, CRC-IPW reaches 0.78 (Q1) and 0.74
  (Q2) of N, against 0.69 and 0.66 for Chapman.
- With the true π, CRC-IPW gives 0.91–1.00. So Z explains too little of how capture probabilities vary across types.
- Five lists are unstable, because 1/π̂ is unbounded: the 90% quantile reaches 5.4 N.

**Extrapolation works.**
- For the number of distinct types in 2B calls, CRC with five lists and KnowSum are within 3% of the truth from
  B = 100 on. CRC with two lists, Chapman and the naive estimator fall 8–39% short.
- More lists help because each pair of lists is compared only among the types the other lists missed. This excludes
  the frequent types that make two lists positively dependent.
- At t = 4, KnowSum's 10–90% range is twice as wide as CRC's on Q1. At t = 11, CRC falls short and KnowSum's 10%
  quantile is negative.

**GPT-6.2-sol against Claude Opus 5.5** (Q1, cut 0.20):
- **Count.** In 600 calls, GPT-6.2-sol produced 766 types and Opus 308. The ratio holds at every cut from 0.08 to
  0.25.
- **Extrapolation.** CRC with ten lists predicts 1,011 and 379 types in 1,200 calls. The lower bounds of N are 1,151
  and 412.
- **Overlap.**
  - The two models are estimated to share 138 types in 1,200 calls each (Jaccard index 0.11).
  - 36% of Opus's ideas also come from GPT-6.2-sol, against 14% the other way.
  - On sub-runs, the shared count is within 8% of the truth from 10 calls per model, while the observed overlap is
    21–25% short.
- **Content.**
  - Opus concentrates on fewer themes, notably health (11.7% of its ideas against 0.6%).
  - Opus adds explicitly hypothetical future uses.
  - GPT-6.2-sol words each theme in more ways.

**Diversity does not follow release, size or reasoning effort.**
- On Q1, Qwen2.5-3B produced 1,932 types in 4,000 calls, and Qwen3-4B 174 in 8,000.
- Among 200 ideas per OpenAI model (cut 0.15), gpt-4.1 gives 70 distinct ideas, gpt-5.4 61 and gpt-6.1-terra 35.
- gpt-6.2-sol gives 56 at reasoning effort high but 36 at max.

### 4.3 Lessons on list design

Details are in `REPORT_list_design.md`.
- **Changing the mechanism of list B hurts.**
  - Lists built with a random-domain prompt or another model mostly produce ideas the default list never produces.
    85–99% of types are reachable from one pool only.
  - This breaks positivity: Chapman rises to 1.3–6 times the truth.
- **Both lists should use the same mechanism.** The remaining dependence then comes only from the long tail of
  per-call probabilities, which is what Z or more lists must handle.
- **Z must not leak the capture count.** A covariate averaged over all captured items of a type rises with the
  number of captures. It must be computed from one random item.
- **Drawing calls without replacement is a flawed evaluation.** It builds in a spurious negative dependence. The
  evaluation now draws calls with replacement.

### 4.4 Limitations

- **The type mapping decides the overlap.** At fine cuts, the same idea worded by two models falls into different
  types. Overlap should be reported at an idea-level cut, with a manual check of the mapping.
- **N itself cannot be estimated.** Report the many-list lower bound with a sensitivity range, or targets at a fixed
  budget, such as the number of distinct ideas in tB calls.

## 5. Lessons across the experiments

1. **Choose lists by mechanism.** Two lists from the same kind of source share their biases. A list from a
   different mechanism is needed, but it must still be able to reach every fact (positivity).
   - Experiment 1: LLM pairs fail and the rule list works.
   - Experiment 2: two LLMs reading the same abstracts fail.
   - Experiment 3: lists from different prompts reach different ideas.
2. **Measure what makes a fact easy to find.** Popularity in the literature (Experiment 2) and how likely an LLM is
   to propose a fact (Experiment 1) are the covariates that fix list dependence. Fitting a more flexible model on
   weak covariates does not help.
3. **Share π̂ across models, but check Assumption 3.**
   - A shared π̂ transfers well when the models' correct outputs are captured like other facts with the same Z:
     KGE models on CoDEx-M, LLMs on PrimeKG.
   - It fails for models that find what no list sees: RotatE on PrimeKG.
   - Refitting π̂ for each model does not fix this.
4. **Prefer IPW, and fall back per Z.** The full weight has smaller bias in theory, but its negative weights make it
   unstable whenever one list is small.
5. **Report bootstrap intervals that refit π̂ and resample the real clusters.** Linearized intervals and
   one-way bootstraps are too narrow.
6. **Fix the question set independently of the lists.** If the lists choose the questions, precision is biased in a
   way CRC cannot repair.

## 6. Reproducing

| Experiment | Environment | GPU work | Inputs not in the repository |
|---|---|---|---|
| 1 | Python 3.11, numpy, pandas, scikit-learn, joblib, matplotlib | LLM lists and scores (vLLM), KGE training (PyKEEN 1.11.1) on Colab L4 | CoDEx data and checkpoint, LLM outputs, linked tables, bootstrap arrays |
| 2 | Same | LLM lists, probes and RotatE on Colab L4/A100 | PrimeKG, MeSH, PubTator3 exports, abstracts, LLM outputs |
| 3 | `requirements.txt` (uv, Python 3.11) | Qwen on Apple silicon (MLX); GPT and Claude via batch APIs | Item embeddings (`*.npy`, regenerable with bge-m3) |

- Each folder's README lists its scripts in pipeline order.
- Each script's docstring gives its usage, inputs and outputs.
- Run Python with `-I` on downloaded data.
- API keys are read from local files and never stored in the repository.
- A DocRED experiment was also run during development, as the earlier "Experiment 2". It is not part of the
  write-up and is not in this repository.
