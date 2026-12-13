# Experiment 2: PrimeKG drug indications

LLMs that list drug indications from memory reproduce well-documented pairs, so almost all of their correct pairs
are on some reference list. A KG embedding model (RotatE) predicts from graph structure and finds correct pairs
that no list contains. Can capture–recapture (CRC) correct the precision of both kinds of models, and which
covariates does it need?

Results and their interpretation are in the main report, [`../REPORT.md`](../REPORT.md) (section 3). This file
describes the setup, the code and the history of the design.

**Stage 4 (December 2026).** The lists and the capture model were revised after two further rounds of experiments.
List 2 is now an LLM memory list (OpenAI ∪ Qwen-7B) instead of an LLM reading abstracts, and q is recalibrated and
refitted for a model when an observable test asks for it. RotatE's precision error falls from -28 to -30% (naive) to
-12 to -14%, and the number of true pairs is 9.6% low. Configuration, results, figure and a self-contained data table
are in [`stage4/`](stage4/README.md). The sections below describe stages 1 to 3.

**Numbering.** This experiment was first called "Experiment 3", so several script docstrings, `REPORT.md` and the
protocols still say "Exp 3". It is Experiment 2 in the paper and in this repository.

## Setup (final design)

- **Truth T.**
  - T holds 8,184 (drug, disease category) indication pairs over 1,681 drugs and 1,262 disease categories. They come
    from PrimeKG (DrugCentral approved indications).
  - Drugs are mapped to MeSH chemicals and diseases to MeSH diseases; diseases are rolled up to depth 4 of the MeSH tree.
  - The world is closed, so the true precision and recall of every model are known.
  - A cluster is a drug.
- **Evaluated models.**
  - Three LLMs answer from memory: Qwen2.5-14B for approved indications (Q14) or for all uses (Q14W), and
    Llama-3.1-8B for approved indications (L8M). Their true precision is 62.6–70.0%.
  - RotatE is trained without the indication edges of 302 held-out drugs and outputs its top 5, 10 or 25 diseases
    for each (KR5, KR10, KR25). Its true precision is 4.4–8.3%.
- **Lists** (verified with T, so they hold true pairs only).
  - List 1 holds the "treat" relations that PubTator3 extracts with BioREx from a random quarter (`BXh2`) or eighth
    (`BXh1`) of PubMed, chosen by a hash of the PubMed id.
  - List 2 (`LR`): Llama-3.1-8B reads the 20 most relevant abstracts for each drug.
- **Covariates Z** (no truth).
  - *Base:* 35 database and literature counts and MeSH indicators for the drug and the disease.
  - *LLM scores* (`probe`): the Yes/No log-odds of Qwen2.5-7B and Llama-3.1-8B for the pair.
  - *Popularity* (`lit`): the number of papers outside list 1's part of PubMed in which PubTator3 annotates the pair.
- **Estimators.**
  - Naive (union), Chapman, and Chapman within MeSH disease categories.
  - CRC-IPW with one π̂ shared by all models, bounded below by 0.05.
  - CRC full weight.
  - CRC-IPW refitted for each model, with its hit indicator in Z.

  Intervals come from 200 bootstrap draws that refit π̂, resampling drugs and disease categories independently
  (pigeonhole bootstrap).

## History of the design

The experiment went through four stages. All of them are kept, because each answers a different question.

| Stage | Lists | Question | Where |
|---|---|---|---|
| 1 | PubTator before 2004 (`BXold`) + one of LR, MR, QM, BX3 | Which list pairs work? Do LLM probes in Z help? | `REPORT.md` §1–3; `results/main_*`, `nop_*`, `loo_*`; figures 1–4 |
| 2 | A random part of PubTator + LR, plus a third list (QM or MR) | Does a third list or the other half of the literature in Z fix RotatE? | `REPORT.md` §7, `PROTOCOL_3list.md`; `results/three_*`, `lit_*`; figures 5–7 |
| 3 (paper draft) | PubTator on 1/4 or 1/8 of PubMed + LR | Paper version, with an ablation of Z | `results/two_final_*` (v1), `results/two_v2_*` (v2, latest); `figures/` |
| 4 (current) | PubTator on 1/4 of PubMed, all 8 choices of the quarter + OpenAI ∪ Qwen-7B memory | Which lists and which q give accurate precision and recall for both kinds of models? | [`stage4/`](stage4/README.md) |

**v1 → v2.** Two preprocessing fixes were made after the paper draft. They change the paper's table by at most
0.6 points, except the full-weight rows; `scripts/compare_v1_v2.py` compares the two versions.
- Three drugs got the MeSH ids that PubTator3 uses (`scripts/add_pt_ids.py`). 78 other drugs, mostly proteins and
  peptides, have no PubTator3 entity at all, and nothing can fix that.
- List 2 reads whole abstracts instead of their first 1,200 characters.

## Code

Each script's docstring states what it reads and writes. Paths are relative to this folder.

| Step | Scripts |
|---|---|
| Truth and mappings | `build_mapping.py`, `lexicon.py`, `add_pt_ids.py` |
| PubTator lists and literature features | `build_bx.py`, `build_bx_split.py` |
| Abstracts and prompts | `fetch_abstracts.py`, `make_prompts.py` |
| GPU jobs on Colab (vLLM generation, probes, KGE) | `scripts/colab/` |
| Parse outputs into lists and model outputs | `parse_llm.py`, `make_kge_data.py`, `parse_kge.py`, `run_all.sh` |
| Covariates | `graph_feats.py`, `make_probe_pairs.py` |
| Stage 1 estimates | `run_crc.py` |
| Stage 2: three lists (Dulce Rubio & Kennedy, 2024) | `run_crc3.py`, `compare_three.py`, `compare_boot.py`, `compare_ablation.py` |
| Stage 3: final two-list estimates | `run_two.py`, `paper_tables.py`, `compare_v1_v2.py` |
| Stage 4: memory lists, revised capture model | `stage4/` (own README; `run.py` and `figure.py` need only `stage4/data/`) |
| Validation only (use T) | `diag_*.py`, `fig_data.py`, `check_trials_pilot.py` |
| Question set fixed by the lists ("design B") | `question_crc.py` |
| Rejected third list (trial registry) | `fetch_trials.py`, `build_trials_list.py` |
| Figures | `plot_results.py` (figures 1–4), `plot_three.py` (figures 5–7) |

Final run and paper table (from this folder; about 10 CPU workers):

```bash
python -I scripts/run_two.py --boot 200 --workers 10 --tag two_v2
TAG=two_v2 python -I scripts/paper_tables.py figures
```

The Colab helper scripts (`scripts/colab/supervise.sh`, `poll.sh`, `launch_*.py`) reflect the original local
setup. They need the `colab` CLI and paths adapted to your machine.

## Results in this folder

| File | Content |
|---|---|
| `results/two_v2_summary.csv`, `results/two_v2_detail.json` | Final design, latest preprocessing. Every (list 1 version, Z, model, estimator): estimate, truth, intervals of both bootstraps, recall, N |
| `results/two_final_*` | The same with the v1 preprocessing (the numbers in the paper draft) |
| `figures/exp2_pi_forest.*`, `figures/tab_exp2_main.tex` | Paper figure and table, v2 |
| `results/main_*`, `nop_*`, `loo_*`, `p_nolit_*`, `preview*` | Stage 1; `preview*` uses unverified lists |
| `results/three_*`, `lit_*`, `z_ablation_oracle.csv`, `pi_accuracy.json` | Stage 2 and its diagnostics |
| `results/figs/fig1`–`fig7` | Stage 1 and 2 figures |
| `REPORT.md`, `PROTOCOL.md`, `PROTOCOL_3list.md` | Stage 1–2 report and protocols, translated from Chinese |

## Not in this repository

`raw/` (PrimeKG, MeSH, PubTator3 exports; 1.4 GB) and `work/` (mappings, abstracts, prompts, LLM outputs, KGE
rankings, lists; about 270 MB) are not committed. The scripts above rebuild them. PrimeKG, MeSH, PubTator3 and PubMed
abstracts are public; NCBI's usage rules apply to the E-utilities downloads.
