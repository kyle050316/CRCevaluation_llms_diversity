# Stage 4: PubTator on a quarter of PubMed | LLM memory lists

This folder holds the configuration kept after two further rounds of experiments on the PrimeKG benchmark: one on how
to fit the capture model q (Experiment 1), one on which two lists to use (Experiment 2). Only the changes that improved
the precision and recall estimates of the six evaluated models are here.

With the kept configuration the number of true pairs N is estimated 9.6% low (sd 3.7). Precision of the three LLMs is
within 1% and recall of RotatE within 3%. Two errors remain: recall of the LLMs is 11 to 12% too high and precision of
RotatE 12 to 14% too low (relative). Both come from true pairs that have no paper outside list 1 (see *Limits*).

## Configuration

| Part | Choice |
|---|---|
| List 1 | PubTator3 "treat" relations found in 2 of the 8 random paper buckets (a random quarter of PubMed) |
| List 2 | An OpenAI model (gpt-6.2-sol) lists the drug's labelled indications from memory, two samples, ∪ Qwen2.5-7B from memory |
| Features of q | *Popularity*: papers on the drug, papers on the disease, MeSH category of the disease. *Literature count*: "treat" papers for the pair in the 6 buckets list 1 does not use (log count, count > 0). *Disease-term facts*: number of entry terms, of tree positions, of MeSH descriptors folded into the term, depth |
| Model for q | One multinomial logit (C = 0.5) for the three observed patterns, fitted on captured pairs |
| Fitting | Cross-fitted by drug; recalibrated until the weights balance; capture probability bounded below by 0.05 |
| Per-model refit | When a model's captured hits are not spread over the patterns as q predicts (p < 0.01), q is refitted with the model's hit indicator. On the full data this happens for the three LLMs and never for RotatE |
| Reporting | Mean over the 8 ways of choosing the two buckets; 200 resamples of drugs |

The two paper counts differ in what they count. Popularity is per entity (isotretinoin has 4,284 papers, hypertension
43,282). The literature count is per pair (the pair isotretinoin and hypertension has 0 "treat" papers).

No feature uses PrimeKG. The lists are verified with the truth T, as in the earlier stages.

## Results

Counts of the 8,184 true pairs, mean over the 8 bucket choices: on both lists 3,930, on list 1 only 1,435, on list 2
only 763, on neither 2,056.

Estimates of precision / recall (%), mean over the 8 bucket choices:

| Model | Truth | Naive | CRC, popularity | CRC, + literature count | CRC, + disease-term facts (kept) |
|---|---|---|---|---|---|
| Qwen-14B, approved | 69.97 / 25.86 | 69.50 / 34.30 | 69.73 / 32.30 | 70.52 / 29.17 | 70.52 / 28.99 |
| Qwen-14B, all uses | 62.58 / 28.10 | 61.94 / 37.15 | 62.19 / 34.87 | 63.01 / 31.61 | 63.00 / 31.41 |
| Llama-8B | 64.17 / 31.51 | 63.39 / 41.58 | 63.63 / 38.92 | 64.15 / 35.22 | 64.15 / 35.04 |
| RotatE, top 5 | 8.30 / 14.08 | 5.79 / 13.38 | 6.10 / 13.47 | 7.08 / 14.19 | 7.15 / 14.14 |
| RotatE, top 10 | 6.46 / 19.54 | 4.59 / 18.94 | 4.80 / 18.91 | 5.53 / 19.76 | 5.56 / 19.62 |
| RotatE, top 25 | 4.42 / 29.67 | 3.20 / 29.33 | 3.33 / 29.19 | 3.86 / 30.65 | 3.90 / 30.57 |

Naive takes the union of the two lists as the whole truth. Recall of RotatE is over the 302 drugs it was asked about.

Errors over the resamples of drugs. The four RMSE columns are relative (%), averaged over the three models of each
kind; the score is their mean.

| Method | N error (%) | sd | Precision, LLM | Recall, LLM | Precision, RotatE | Recall, RotatE | Score |
|---|---|---|---|---|---|---|---|
| Naive | -25.1 | 1.1 | 1.0 | 32.3 | 29.0 | 7.3 | 17.4 |
| CRC, popularity | -21.2 | 1.3 | 0.6 | 24.2 | 25.5 | 7.3 | 14.4 |
| CRC, + literature count | -10.3 | 3.4 | 1.0 | 13.0 | 15.4 | 8.7 | 9.5 |
| CRC, + disease-term facts (kept) | -9.6 | 3.7 | 1.0 | 12.5 | 15.0 | 8.8 | 9.3 |
| Kept features, one q for all models | -9.6 | 3.7 | 3.0 | 14.4 | 14.9 | 8.6 | 10.2 |

![Stage 4 figure](figures/stage4_p2_memory.png)

How to read the figure:

- **(a)** All true pairs are sorted by their estimated capture probability and cut into ten equal groups. A point on the
  dashed line means the estimate is right. With popularity only, the lowest group has an estimated probability of
  0.68 and 0.34 of it is captured. With the literature count the curve moves to the line. It stays below the line for
  the weakly documented pairs: where the method says 0.43, 0.28 are captured.
- **(b)** For each model, the share of its correct pairs that the lists hold (horizontal) against the share the
  estimator assumes (vertical). A point above the line means the estimator believes it sees more of the model's correct
  pairs than it does, so it reports too few correct pairs. The LLMs sit at 0.99 on both axes. For RotatE the lists hold
  0.70 to 0.73; Naive assumes 1.00, popularity 0.95, the kept configuration 0.82.
- **(c)** Relative error of precision; bars are the 2.5 to 97.5 percentile over the resamples. For the LLMs every
  method is within about 1%, because nearly all of their correct pairs are on a list. For RotatE the error goes from
  -28 to -30% (Naive) to -12 to -14% (kept), and the intervals of the kept configuration reach zero.
- **(d)** Relative error of recall. For the LLMs it falls from +32% (Naive) to +11 to +12% (kept); what is left is the
  shortfall in N. For RotatE all methods are close to zero, because numerator and denominator are short by a similar
  share.

## Limits

- The error sits in one place. By number of "treat" papers outside list 1, estimated / true pairs are: none 1,510 /
  2,164; 1 to 3: 1,001 / 1,106; 4 to 19: 1,362 / 1,390; 20 or more: 3,525 / 3,524.
- 1,471 true pairs are in none of the seven sources that were tried (all of PubTator, three abstract readers, a label
  reader, two memory models). A feature can only change the weights of captured pairs, so no feature brings these back.
  Six further feature groups were tested (counts derived from the lists themselves, MeSH siblings named by the lists,
  literature of the siblings, papers with another relation type, age of the papers, output of an unused source); none
  improved the score by more than 0.1.
- The choice of buckets matters: the N error ranges from -14.2% to -7.2% over the 8 choices. Report the mean.
- Fewer buckets in list 1 mean less bias and more variance. N error and sd with 1, 2, 4 and all 8 buckets:
  -6.8 ± 6.5, -9.5 ± 3.8, -11.7 ± 2.1, -14.5 ± 1.3 (screening runs; the last without a literature count, which then
  has no papers left).

## What changed since stage 3, and what each change bought

Scores are as defined above. Rows marked * are from the screening runs (40 resamples; not in this repository).

| Change | Effect |
|---|---|
| List 2: an LLM reading abstracts → memory lists | With one bucket in list 1: Llama reader 14.1, OpenAI memory 10.2, OpenAI ∪ Qwen-7B memory 9.7 * |
| List 1: two buckets, all 8 choices averaged | 9.1 against 9.7 (one bucket), 9.4 (four), 10.0 (all papers) * |
| Literature count from every bucket list 1 does not use | 14.4 → 9.5; N error -21% → -10% |
| Disease-term facts | 9.5 → 9.3 |
| Per-model refit when the balance test rejects | 10.2 → 9.3; LLM precision RMSE 3.0 → 1.0 |
| Recalibration of the weights | On the stage 3 lists the N estimate moved by more than 20 points with the regularisation strength; with it, it does not |
| One multinomial logit for the three patterns | At least as good as two binary models, splines, boosting and a neural network on the stage 3 lists |
| Second-stage matching of disease names | Recovers 85% of the names the rules miss; 3 to 15 points more true pairs on every LLM list |
| PrimeKG degree features removed from q | No loss; every feature now exists without the knowledge graph |

OpenAI memory without Qwen-7B memory gives the same accuracy (9.3 against 9.1 *), so list 2 can be the OpenAI list alone.

Tried and not kept: abstract readers (Llama, Mistral, Qwen3.5) and an FDA-label reader as lists or parts of lists;
unions of several sources on one side; three-list estimators; name and graph embeddings in q; LLM yes/no scores once the
literature count is in; counts derived from the lists themselves; whether a drug has a label or abstracts; separate
coefficients for pairs without literature; removing doubtful truth pairs.

## Files

| File | Content |
|---|---|
| `crc.py` | The estimator: cross-fitted multinomial logit, recalibration, balance test, per-model refit |
| `run.py` | Runs the three feature sets on the 8 bucket choices and on the resamples |
| `figure.py` | Summary tables and the figure |
| `build_table.py` | Builds `data/` from `work/` and `raw/` (not in the repository) |
| `lists/openai_memory.py` | The OpenAI memory list |
| `lists/name_map.py` | Second-stage matching of disease names |
| `data/pairs.csv.gz` | One row per true pair: bucket counts, list membership, features, model hits |
| `data/model_counts.csv` | Number of predictions of each model, by drug |
| `results/point.csv`, `results/boot.csv` | One row per bucket choice × feature set (× resample) |
| `results/summary.csv`, `results/summary_methods.csv` | The two tables above with intervals |
| `results/calibration.json` | Panel (a) |

`run.py` and `figure.py` need only `data/`, so the results can be reproduced from this repository (about one minute on
10 cores; packages: numpy, pandas, scipy, scikit-learn, threadpoolctl, and matplotlib for the figure). Run from
`exp2_primekg/`:

```bash
python -I stage4/run.py --boot 200 --workers 10
python -I stage4/figure.py
```

The Qwen2.5-7B memory list and the six model outputs are those of the earlier stages (`scripts/colab/llm_mem.sh`,
`scripts/parse_llm.py`, `scripts/parse_kge.py`).
