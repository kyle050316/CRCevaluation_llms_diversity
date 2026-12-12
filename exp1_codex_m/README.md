# Experiment 1: CoDEx-M triple classification

Can one capture–recapture (CRC) weight, fitted once from two verified lists, estimate the precision and recall of
many different knowledge-graph models? And which lists and covariates make the CRC assumptions hold?

Results and their interpretation are in the main report, [`../REPORT.md`](../REPORT.md) (section 2). This file
describes the setup, the code and how to rerun it.

## Setup

- **Data.** CoDEx-M (Safavi & Koutra, 2020), a KG extracted from Wikidata. The triple-classification test pool has
  10,311 true triples and 10,311 hard negatives over 8,952 head entities.
- **Models g.**
  - The main model is ComplEx with the checkpoint of Chen et al. (2021) ("ssl-relation-prediction"); its true
    precision is 82.9%.
  - The official CoDEx checkpoints could not be downloaded, so seven more models were trained with PyKEEN 1.11 on a
    Colab L4 (`scripts/train_kge.py`): ComplEx, DistMult, TransE, RotatE, RESCAL, TuckER and ConvE. Their test MRR
    is 0.21–0.33. Each model labels a pool triple true when its score passes a per-relation threshold tuned on the
    validation pool.
- **Lists.** Each list answers queries (h, r) without seeing the candidates. Its answers are linked to candidate
  tails and verified with the hidden labels, so a list contains only true facts.
  - Six LLM lists: Qwen2.5-7B and Llama-3.1-8B, each prompted three ways. I+K gives the Wikipedia introduction of h
    and lets the model use its own knowledge; I gives the introduction only; M gives nothing (memory only).
  - A rule list mined from the CoDEx-M training graph, AMIE-style (`scripts/build_struct_list.py`).
  - The main pair is list 1 = the union of the six LLM lists and list 2 = the rule list.
- **Covariates Z** (no labels, and nothing from the two evaluated lists).
  - *Base Z:* relation, entity types and degrees, and features of the Wikipedia introduction of h.
  - *Enriched Z:* adds the score of the main g, Wikidata popularity (sitelinks, article counts), and LLM scores.
    The LLM scores are the Qwen and Llama log-probabilities of generating the tail and their Yes/No judgement of the
    triple (`scripts/zfeat.py`).
- **Estimators.**
  - Naive (union).
  - Chapman.
  - Stratified Chapman, by relation.
  - CRC-IPW with weight 1/π̂(Z), where π̂ = s11 / (s11 + s10·s01) from a multinomial logistic pattern model.
  - CRC full weight (DR/DKJ).
  - Per-Z fallback, which uses IPW where the full weight is negative.

  π̂ is cross-fitted over head entities and bounded below by 0.02.

## Code

Scripts are listed in pipeline order. Each script's docstring gives its usage, inputs and outputs.

| Step | Scripts |
|---|---|
| Score the pool with the main g | `build_g.py` |
| Item table and (h, r) queries | `build_features.py`, `build_prompts_modes.py` |
| LLM lists (Colab GPU, vLLM) | `gen_vllm.py`, `colab_main.sh`, `colab_run_lists.sh`, `colab_modes.sh` |
| Link and verify list answers | `fetch_aliases.py`, `link_lists.py` |
| Rule list | `build_struct_list.py` |
| Label-free covariates | `fetch_popularity.py`, `build_score_prompts.py`, `score_vllm.py`, `colab_score.sh`, `zfeat.py` |
| CRC estimators | `crc.py` |
| Natural list pairs and their dependence | `natural.py`, `summarize_natural.py`, `diag_dep.py`, `alt_lists.py`, `theta_calib.py` |
| Simulations | `sim.py`, `summarize_sim.py`, `nuis_test.py` |
| Is π̂ right? Which Z helps? | `pi_check.py`, `z_eval.py`, `z_enrich.py`, `eval_compare.py` |
| Seven more models (Colab GPU) | `train_kge.py`, `colab_kge.sh`, `watch_kge.sh` |
| Cluster bootstrap, several models, interval coverage | `boot_fit.py`, `eval_ab.py`, `plot_ab.py`, `plot_ab_en.py` |
| Question set fixed by the lists ("design B") | `question_crc.py`, `question_loglin.py`, `recall_design_b.py` |
| One human list + one AI list (a reformulation check) | `human_ai.py`, `human_ai_sim.py`, `human_ai_codex.py` |

## Results in this folder

| File | Content |
|---|---|
| `results/natural_main_summary.csv`, `results/natural_main_*.json` | Every pairing of the seven lists: dependence (OR given Z), capture and precision estimates |
| `results/diag_dep_*.json` | Dependence diagnostics of the natural LLM lists (use the labels) |
| `results/sim_main_500*.csv`, `results/nuis_test.csv` | Simulation on the real truth set: bias, RMSE and interval coverage of each estimator |
| `results/theta_calib.csv`, `results/alt_lists.csv` | Sensitivity to an assumed dependence parameter; two cheap alternative list designs |
| `results/figs/pi_check_*`, `results/figs/zeval_*`, `results/figs/z_enrich_*`, `results/figs/compare_*` | Calibration of π̂ and the effect of each covariate group, per list pair |
| `results/ab_results.json`, `results/figs/ab_A.png`, `results/figs/ab_B.png` | Eight models with one π̂ (check A); bootstrap intervals and their coverage over 100 random halves (check B) |
| `results/figs/paper/exp1_models.*`, `results/figs/paper/exp1_intervals.*` | The figures used in the paper |
| `results/question_crc_b200.json` | Design B (questions selected by the lists) |
| `results/human_ai/` | Simulation and CoDEx-M check of the one-human-list + one-AI-list formulation |

The script `eval_ab.py` calls the two checks "experiments A and B"; they are both part of this experiment.

## Rerunning

Python 3.11 with numpy, pandas, scikit-learn, joblib and matplotlib runs the analyses on CPU. The LLM lists, LLM
scores and KGE training ran on Colab GPUs with vLLM 0.x and PyKEEN 1.11.1. Run Python with `-I` on downloaded data.

Main commands, from this folder, with `W=work`:

```bash
python -I scripts/boot_fit.py $W/linked_feat.pkl $W/popularity.json $W/scores $W/boot/full_1000.npz full 1000
python -I scripts/boot_fit.py $W/linked_feat.pkl $W/popularity.json $W/scores $W/boot/half_100x60.npz half 60 100
python -I scripts/eval_ab.py $W/linked_feat.pkl $W/popularity.json $W/scores $W/kge $W/boot/full_1000.npz $W/boot/half_100x60.npz results/ab_results.json
python -I scripts/plot_ab.py results/ab_results.json results/figs/ab
```

The full bootstrap takes about 17 minutes and the 6,100-fit half-sample check about 34 minutes on 8 CPU cores.

## Not in this repository

The `raw/` and `work/` folders are not committed. Together they take about 1.3 GB and are rebuilt by the scripts above.
- `raw/`: the CoDEx repository and the ComplEx checkpoint.
- `work/`: query files, LLM outputs, linked item tables (`linked_*.pkl`), LLM scores, KGE pool scores and the
  bootstrap weight arrays.
