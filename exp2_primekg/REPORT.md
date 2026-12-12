# Experiment 2 (PrimeKG drug indications): report

*This report was written under the earlier numbering, in which this was Experiment 3. File paths below are relative to the original working folder; in this repository, scripts are in `scripts/` and results in `results/`.*

Date: 2026-11-29. See `../PROTOCOL.md` for the procedure. The truth in this experiment is known exactly (closed world), so no adjudication is needed.

## 1. Setup (as measured)

**Truth T**

- Source: PrimeKG indication edges, i.e., DrugCentral approved indications.
- Mapping: drugs are mapped to MeSH chemicals and diseases to MeSH diseases; all are then rolled up to level 4 of the MeSH disease tree.
- Size: T = 8,184 pairs, covering 1,681 drugs and 1,262 disease categories.
- Negatives: 32,966 contraindication pairs serve as explicit negatives.
- Excluded: off-label uses, and pairs that are both an indication and a contraindication after rolling up; 3,530 pairs in total.
- Closed world: every in-scope pair not in T counts as false, so the true precision and recall of every evaluated model can be computed directly.

**Lists**

| List | Mechanism | Coverage of T | Precision without filtering |
|------------------|------------------|------------------|------------------|
| BX | "treat" relations from PubTator3 (BioREx extraction model, all of PubMed) | 75% | 2.2% |
| BXold | Same, only papers with PMID \< 15 million (before about 2004) | 58% | 3.7% |
| BX3 | Same, at least 3 papers | 66% | 4.3% |
| LR | Llama-3.1-8B reads the 20 abstracts retrieved for each drug | 40% | 23% |
| MR | Mistral-7B reads the same abstracts | 35% | 31% |
| QM | Qwen2.5-7B from memory, given only the drug name | 22% | 70% |

**Evaluated models**

| Evaluated model | Output pairs | True precision | True recall |
|------------------|------------------|------------------|------------------|
| Q14: Qwen2.5-14B lists approved indications from memory | 3,024 | 70.0% | 25.9% |
| Q14W: same, asked to list all uses | 3,675 | 62.6% | 28.1% |
| L8M: Llama-3.1-8B from memory | 4,019 | 64.2% | 31.5% |
| KR5 / KR10 / KR25: RotatE, 302 held-out drugs, top 5 / 10 / 25 predictions per drug | 2,361 / 4,209 / 9,353 | 8.3% / 6.5% / 4.4% | 2.4% / 3.3% / 5.0% |

ComplEx failed to train (the loss stayed at ln 2; precision 0.7%) and was dropped. TxGNN was not run; RotatE at three thresholds takes its place.

**Z (uses no truth)**

- Drug features: number of targets, side effects, contraindications, drug–drug edges, and literature count.
- Disease features: number of associated genes, phenotypes, disease–disease edges, contraindications, and literature count.
- Correction of 2026-11-29: the contraindication counts come from DrugCentral, the same source as the truth. They fail the criterion "obtainable without knowing the truth", so they have since been removed from Z. The tables in this section and in §2 were run before the removal; under the setup of §7, results before and after the removal are nearly identical.
- MeSH disease categories (27 categories).
- When neither list is PubTator, pair-level PubTator counts are also added. They are not added when one list is PubTator, since that would violate positivity.
- The probe version also adds the answers of Qwen-7B and Llama-8B to "Is X an approved indication of Y?": log P(Yes) − log P(No), and whether it is greater than 0. The AUCs of these two probes against T are 0.71 and 0.72.

**Estimation**

- Intervals: bootstrap by drug, 200 replicates, refitting π in each.
- Version: the main results use the ideal version, in which lists keep only facts in T, as in the paper's setting.

## 2. Main results (ideal version, mean \|error\|, in percentage points)

| Lists A + B | OR of the two lists given Z (on T) | Z | LLM evaluated models: union | Chapman | Shared IPW | Model-specific IPW | RotatE: union | Chapman | Shared IPW | Model-specific IPW |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| BXold + LR | 3.3 / 2.4 | base | 2.5 | 9.0 | 2.7 | **0.7** | 2.5 | 1.8 | 2.2 | 2.2 |
|  |  | probe | 2.5 | 9.0 | **0.9** | 1.0 | 2.5 | 1.8 | 2.2 | 2.2 |
| BXold + MR | 2.8 / 2.0 | base | 3.2 | 10.2 | 3.9 | **0.7** | 2.6 | 1.7 | 2.1 | 2.2 |
|  |  | probe | 3.2 | 10.2 | **1.4** | 1.0 | 2.6 | 1.7 | 2.2 | 2.2 |
| BX3 + LR | 29.3 / 18.6 | base | 1.8 | 1.0 | 1.3 | 1.7 | 2.5 | 2.3 | 2.4 | 2.4 |
| BXold + QM | 1.2 / 0.7 | base | 7.3 | 10.1 | 19.6 | 4.8 | 2.7 | 1.6 | 1.4 | 1.6 |
|  |  | probe | 7.3 | 10.1 | 12.0 | 4.6 | 2.7 | 1.6 | 1.6 | 1.6 |
| LR + QM | 2.2 / 2.1 | base | 6.1 | **1.8** | 11.3 | 4.4 | 3.6 | 3.4 | 1.4 | 2.4 |
|  |  | probe | 6.1 | 1.8 | 10.1 | 3.7 | 3.6 | 3.4 | 1.6 | 2.5 |
| MR + QM | 2.1 / 2.0 | base | 7.4 | 2.0 | 9.9 | 3.3 | 3.6 | 3.4 | 1.4 | 2.3 |
| LR + MR | 52.9 / 52.0 | base | 8.6 | 8.3 | 8.3 | 8.5 | 3.6 | 3.5 | 3.5 | 3.5 |

- In the second column, the value before the slash is the OR under the base Z, and the value after it is the OR under the probe Z. List pairs with only one row were run with the base Z only.
- There are 3 LLM evaluated models, and the table averages over them; RotatE also has 3.
- RotatE's true precision is only 4%–8%, so an absolute error of 2 percentage points amounts to a relative error of 25%–40%.
- Per-model errors, intervals and balance tests are in `main_base_summary.csv`, `main_probe_summary.csv` and the corresponding `*_detail.json`.

Interval coverage:

- LLM evaluated models: with BXold + LR / MR and probes added, shared IPW and model-specific IPW both cover 3/3, with intervals about 3.6 percentage points wide.
- RotatE: 0/3 coverage in most settings.

## 3. Conclusions

1.  **When the two lists come from different mechanisms and both draw on the literature (PubTator extraction + an LLM reading the literature), the method works well on LLM evaluated models.**
    - Shared IPW with probes: error of 0.9–1.4 percentage points, intervals cover 3/3.
    - Union scoring underestimates by 2.5–3.2 percentage points, with 0/3 coverage.
    - This agrees with the conclusions of Experiment 1 (CoDEx-M) and of the DocRED experiment (old Experiment 2, not in this repository): putting information about the list mechanism (LLM confidence probes) into Z lets shared weights transfer.
2.  **When the two lists share a mechanism (two LLMs read the same abstracts; OR about 52), CRC reduces to union scoring**: all estimators underestimate by 8–9 percentage points. The lists must come from different mechanisms.
3.  **When one list is "LLM from memory", shared weights overestimate by 9–20 percentage points**; with the yes/no probes added, the error only drops to 10–12.
    - Reason: the evaluated LLMs themselves also output from memory, so their mechanism overlaps with that of QM. This violates Assumption 3. The balance test gives p-values of 1e-60 to 1e-5 for the LLM evaluated models.
    - The yes/no probes only partly reflect "whether this LLM would list it".
    - Model-specific IPW has errors of 2.5–4.8 percentage points.
4.  **All methods underestimate "discovery-type" evaluated models such as RotatE.**
    - Of the facts it gets right, 40%–56% are captured by neither list, mostly obscure indications with little literature; for LLM evaluated models this share is only 4%–11%.
    - CRC recovers only a small part: the relative error is about 40% for the union and about 22%–35% for IPW.
    - The balance test does not reject for RotatE, so the problem is not Assumption 3 but that Z is not yet fine enough. Z cannot single out the facts that both lists find hard to capture; positive correlation concentrates there and causes the underestimate.
5.  **When lists are not filtered (real version), all estimators are off by 20–90 percentage points** (see `preview*_summary.csv`). Most entries on the literature and LLM lists are not approved indications, so lists must be verified first. This is consistent with the paper's setting.
6.  The full weight (full_w, i.e., DKJ) gives intervals over a hundred percentage points wide in combinations that include QM, so it is unusable. The reason is the same as in the DocRED experiment: negative weights.

## 4. Compute resources

- Everything ran on Colab, using only L4 (plus one T4 run of about 20 minutes); no A100 was used.
- The L4 session was reclaimed 4 times. The cause: once the local client disconnected, the session was treated as idle. After switching to running directly in the kernel, with the local client kept connected and a heartbeat printed every 20 seconds, it ran for 3 hours without interruption.
- About 6–7 L4 hours in total. I have stopped the last session. The user's own A100 sessions (countdown-adaptive, countdown-entropy) were not touched.

## 5. Possible improvements

1.  Give the "from memory" list a probe closer to its mechanism, such as how often the list's LLM names the disease across repeated samples, in place of the current yes/no confidence.
2.  For discovery-type evaluated models:
    - add Z features that can distinguish obscure indications, such as whether the disease is a rare disease and the drug's market launch year;
    - or add a list from a third mechanism, such as a list from a rare-disease database.
3.  First pass real-version lists through independent verification (retrieval plus an LLM checking the evidence), then estimate list accuracy as a function of Z.
4.  Replace or supplement RotatE with TxGNN.

## 6. Files

- Scripts: `scripts/build_mapping.py`, `lexicon.py`, `build_bx.py`, `fetch_abstracts.py`, `make_prompts.py`, `parse_llm.py`, `make_kge_data.py`, `parse_kge.py`, `run_crc.py`, and `scripts/colab/` (vLLM generation, probes, KGE, supervisor scripts).
- Intermediate files: `work/truth.json`, `work/lists/*.json`, `work/builders/*.json`, `work/probe_*.jsonl`, `work/raw_llm/`.
- Results: `results/main_base_*`, `results/main_probe_*`, `results/preview*_*`.

## 7. Follow-up: three lists and an improved Z (2026-11-29)

The detailed plan and all intermediate results are in `../PROTOCOL_3list.md` (§4–§11).

**Three changes in this stage**

1.  **List A:** PubTator uses only a random 1/4 or 1/8 of papers, drawn by a hash of the PMID (BXh2 / BXh1), instead of a cutoff at 2004. The old cutoff gave new drugs after 2004 a capture probability of exactly 0, which violates positivity.
2.  **New Z feature:** the number of treat papers for the drug–disease pair in a separate, non-overlapping 1/2 of the papers.
    - The two parts of the papers do not overlap, so this feature does not determine any list and does not violate positivity.
    - It directly measures "how much literature this drug–disease pair has", which is exactly the hidden factor that all lists depend on.
3.  **Three-list estimation (Dulce Rubio & Kennedy 2024):**
    - the third list C is QM or MR;
    - the identifying assumption is 2a (among the edges that LR misses, A and C are conditionally independent) or 2b (no three-way interaction);
    - a new log-linear 2b estimator: no three-way term, and the pairwise interactions use only low-dimensional features.

**Results** (ideal version, 200 bootstrap replicates by drug; `results/lit_main_*`, `results/three_ll_*`; figures `figs/fig7_new_z_forest.png`, `figs/fig6_lit_main_compare.png`)

| Estimator | N error | LLM: error (coverage) | RotatE: relative error (coverage) | RotatE interval width |
|---------------|---------------|---------------|---------------|---------------|
| Union scoring | −33% | 1.8 points (11/12) | −40% (0/12) | 27% |
| Two-list IPW, original Z | −31% | 1.3 (12/12) | −39% (0/12) | 27% |
| **Two-list IPW, new Z** | **−13%** | **0.3 (12/12)** | **−23% (8/12)** | 49% |
| Three-list log-linear 2b, new Z, C = QM | −8% \~ −9% | 0.8 \~ 1.2 (6/6) | **−11% \~ −13% (6/6)** | 58% \~ 68% |
| Three-list log-linear 2b, new Z, C = MR | −18% \~ −23% | 1.0 (6/6) | −29% \~ −30% (2/6) | 32% \~ 50% |

The first three rows average over 4 list combinations; the last two rows are the two groups in which C is QM and MR, respectively.

**Conclusions**

1.  **The largest improvement comes from Z, not from the number of lists.** After adding the other half of the literature to two-list IPW:
    - the OR of A and B given Z falls from 11.8 to 2.5;
    - the underestimate of N falls from 31% to 13%;
    - the underestimate of RotatE falls from 39% to 23%, and 8 of 12 intervals cover the truth;
    - the error for LLM evaluated models falls from 1.3 to 0.3 points.
    - A check with the truth: under the best π that Z can give, RotatE's remaining error (Assumption 3) falls from −20% to between −1% and −6%.
    - The balance-test p-values for LLM evaluated models rise from about 1e-45 to between 1e-8 and 1e-24: still rejected, but much weaker.
2.  **With C = QM, a third list improves results one step further.** RotatE reaches −11% to −13% with 6/6 coverage, at the cost of wider intervals (about ±30% of the true value). C = MR does not help, because MR is almost nested in LR.
3.  **Remaining problems**
    - RotatE is still underestimated by 11%–23%.
    - The three-way interaction of 2b is still not 0 in the QM combinations (−0.5 to −1.05), so the three-list results hold only approximately.
    - All lists are ideal-version lists.
4.  **Tried, but did not help**
    - ClinicalTrials.gov trial registrations: trials produce papers, so they have a direct causal path to PubTator. A pilot on 200 drugs gave OR(A, C \| Z) ≈ 5, so the remaining drugs were not fetched.
    - Graph-structure features such as the overlap between drug targets and disease genes: their AUC for RotatE hits is only 0.47.

### 7.1 Final version: contraindication counts removed, and two kinds of bootstrap (`results/lit_final_*`)

- **Composition of Z:** only quantities that can be obtained without knowing the truth.
  - DrugBank target counts and drug–drug interaction counts; SIDER side-effect counts;
  - disease gene counts; HPO phenotype counts; disease–disease edge counts in Mondo;
  - literature counts for drugs and diseases; MeSH categories; two LLM probes;
  - treat paper counts in the other half of the papers.
- **Two ways to compute intervals:**
  - Resampling by drug: drugs are independent of one another, and edges of the same drug may be correlated;
  - Two-way resampling of drugs and diseases (the pigeonhole bootstrap of Owen 2007): drugs and diseases are each resampled with replacement, and the number of copies of an edge is "the number of times its drug is drawn × the number of times its disease is drawn". This also accounts for the correlation that comes from "different drugs sharing the same disease".

| Estimator | N error | LLM: mean relative error | LLM coverage: by drug / two-way | LLM interval width: by drug / two-way | RotatE: mean relative error | RotatE coverage: by drug / two-way | RotatE interval width: by drug / two-way |
|---------|---------|---------|---------|---------|---------|---------|---------|
| Union scoring | −33% | −2.8% | 11 / 12 | 8% / 14% | −40% | 0 / 0 | 27% / 41% |
| Two-list IPW (new Z) | −8% \~ −18% | +0.3% | 12 / 12 | 10% / 21% | −23% | 8 / 12 | 48% / 83% |
| Three-list log-linear 2b, model-specific, C = QM | −9% | +1.6% | 6 / 6 | — | **−11% \~ −13%** | — | — |
| Three-list log-linear 2b, model-specific, C = MR | −18% \~ −23% | −1.5% | 6 / 6 | — | −28% \~ −30% | — | — |
| Three-list log-linear 2b, model-specific (4 combinations combined) | — | 0.0% | 12 / 12 | 10% / 25% | −21% | 8 / 12 | 52% / 87% |

The coverage columns show "number covered / number of intervals": the first three rows have 4 list combinations × 3 evaluated models = 12 intervals, and the C = QM and C = MR rows have 6 each. Width is the interval width as a percentage of the true value.

**Conclusions**

1.  **Removing the contraindication counts leaves the results essentially unchanged.** RotatE's error under two-list IPW is −23% (−23% before the removal); with three lists (C = QM) it is −11% to −13% (also −11% to −13% before the removal).
2.  **Intervals from resampling by drug are too narrow.** Two-way intervals are about 1.7–2 times as wide, which shows that different drugs are indeed correlated through sharing the same disease.
    - With two-way intervals, the coverage of two-list IPW for RotatE rises from 8/12 to 12/12.
    - But the interval width is about ±40% of the true value, so the intervals carry limited information.
    - Union scoring still covers 0/12 even with two-way intervals, because its bias is too large.
3.  **From now on, reported intervals should be based on two-way resampling.**
