# Idea-overlap capture–recapture pilot

How many distinct semantic ideas can a language model produce for an open-ended question, and how much do two
models overlap? This repository applies capture–recapture (CRC) to that question. Each model call is a "capture"
occasion, and each semantic idea type is a "unit".

**Status (2026-11-28):** pilot stage.
- List designs and covariates (Z) have been tested on Qwen3-4B, with one validation on GPT-6.2-sol.
- A K-list extension, following Dulce Rubio & Kennedy, has been tested on Qwen3-4B.
- See [Results so far](#results-so-far) and [Next steps](#next-steps).

## Estimator

- Budget: B calls, split into two lists A and B of B/2 calls each.
- Each idea type i that was seen has a capture pattern: 10 (A only), 01 (B only) or 11 (both).
- Model: a 3-class softmax over the patterns, with covariates Z_i, gives q10, q01, q11. Write
  q1 = q10 + q11, q2 = q01 + q11 and q12 = q11.
- If the two lists are independent given Z, the probability of being seen is
  `pi(z) = q12(z) / (q1(z) q2(z))`.
- Estimate: `N_hat = sum over seen types of 1 / pi_hat(Z_i)`. This is the plug-in (IPW) form of
  Das, Kennedy & Jewell's two-list identification; the augmentation term is dropped.

Baselines:
- two-list observed count (no correction);
- Chapman;
- KnowSum (smoothed Good–Toulmin).

Z must use only the items' text, never counts or ground truth.

## Repository layout

```
scripts/       all code (generation, semantic mapping, features, diagnostics, figures)
data/          generated items, type mappings, features and analysis outputs (JSON / JSONL / logs)
  qwen_big/      8,000 i.i.d. Qwen3-4B calls per question (the large reference pool)
  qwen_mech/     list-B mechanisms: default 8,000 + random domain, persona, Qwen2.5-3B 4,000 each
  gpt_mech/      GPT-6.2-sol, 20 ideas per call: 200 default + 200 random-domain calls (Q1)
  gpt54/         GPT-5.4 generations (Batch API)
  pooled/        pooled Qwen + GPT-5.4 semantic mapping
  diversity_probe/  small OpenAI probe of which settings give the most diverse ideas
figures/       all figures (figures/old_without_replacement: superseded evaluation, kept for the record)
docs/          method notes: multilist_method.md (K-list estimator), extrapolation_target.md (D(tB) as a target parameter)
REPORT_list_design.md   detailed write-up of the list-design and Z experiments (in Chinese)
requirements.txt        exact package versions (Python 3.11, uv)
```

Item embeddings (`*.npy`, about 340 MB) are not committed. They can be regenerated from the item files with bge-m3
(`scripts/semantic.py`, `scripts/gpt_mech_analyze.py`). The small mode-answer embeddings (`*_modes_emb.npy`) are
committed.

## Questions

- **Q1:** uses of an LLM.
- **Q2:** hypotheses for why LLM reasoning fails.

Ideas are mapped to types by clustering canonical-sentence embeddings with average-linkage cosine distance. Two
granularities are used: thresholds 0.12 (coarse) and 0.08 (fine).

## Pipeline

All GPU work runs one job at a time (MLX on Apple silicon, memory capped).

| Step | Scripts |
|---|---|
| Generation (Qwen, local) | `gen.py`, `gen_mech.py`, `run_qwen_big.sh`, `run_mech2.sh` |
| Generation (OpenAI) | `gen_openai.py`, `diversity_probe.py`, `gpt_mech.py` (key read from `~/.config/idea_pilot/openai_key`, never printed) |
| Items, canonical text, embeddings, types | `prep_items.py`, `semantic.py`, `threshold_types.py`, `gpt_mech_analyze.py` |
| Judge-based mapping (early pilot) | `semantic.py`, `apply_adjudication.py`, `audit_sample.py`, `audit_score.py`, `debug_judge.py` |
| Covariates Z | `score_logprob.py`, `score_logprob_own.py`, `modes.py`, `mc_pref.py`, `verbal_prob.py` |
| Estimators | `estimate.py`, `pair_estimate.py`, `summarize.py` |
| Total N from whole pools | `estimate_total.py`, `plot_total.py` |
| GPT extrapolation check | `diagnose_gpt_extrap.py` |
| Diagnostics | `diagnose_multilist.py`, `diagnose_big.py`, `diagnose_mech.py`, `diagnose_ownz.py`, `diagnose_crossfit.py`, `diag_*.py`, `decompose.py`, `diagnose_pi.py`, `budget_curves.py`, `sim_heterogeneity.py` |
| Figures | `plot_*.py` |

Each script's docstring states what it reads and writes.

## Evaluation world

A sub-run of budget B draws B/2 calls for each list, independently and with replacement, from that list's pool of
real generations. The truth is the number of types either pool contains.

Drawing calls with replacement makes the lists exactly independent given the type. Drawing without replacement
built in a spurious negative dependence; the old figures are kept in `figures/old_without_replacement`.

As a check, IPW with the true pi (computed from pool frequencies) gives 0.86–1.08 of the truth at every budget and
for every design.

## Results so far

All numbers are the median estimate / truth over 50 sub-runs.

1. **Changing the mechanism of list B makes things worse.**
   - Lists built with a random-domain prompt or another model mostly produce ideas the default list never produces:
     85–99% of types are reachable from one pool only.
   - This breaks positivity. Chapman rises to 1.3–6x the truth, and IPW to as much as 18x.
   - An oracle Z does not fix it.
   - Figures: `figures/mech_chapman.png`, `figures/mech_dependence.png`.
2. **Both lists should use the same mechanism.** The remaining dependence comes only from heterogeneity in the
   per-call probability of each idea (a long tail). Every estimate then rises with budget. For example, Chapman
   goes from 0.2–0.3 at B = 200 to 0.8 at B = 3200.
3. **The covariates carry almost no information about idea frequency.**
   - The log-prob features were computed as a log-mean-exp over all captured items of a type. This leaks the capture
     count: types caught by both lists get a mechanically higher Z.
   - With one random item per type, the canonical-sentence log-prob gives the same result as Chapman.
   - Only mode similarity (and, on Q1, the core-sentence log-prob) keeps a little signal.
   - Cross-fitting the softmax changes almost nothing.
   - See `scripts/diagnose_crossfit.py` and section 4.1 of the report.
4. **GPT-6.2-sol ($2.55) agrees with Qwen.** See `figures/gpt_mech.png`.
5. **Multiple lists help.** Method: [docs/multilist_method.md](docs/multilist_method.md); code:
   `scripts/diagnose_multilist.py`; figures: `figures/multilist_{N,D}_thr{08,12}.png`.
   - Setup: the same B calls are split into K exchangeable lists. Following Dulce Rubio & Kennedy (2024), two lists
     are assumed independent only among the types that the other lists missed. Without X, this is Chao's estimator,
     and K = 2 is the two-list estimator above.
   - **For N:** with 10 lists, the estimate is 0.1–0.2 of N_ref higher than Chapman at every budget. It is still a
     lower bound, as theory predicts: the expected-count version matches the median. The J = 3 version is close to 1
     at B ≥ 800, but it is unstable at small budgets and can overshoot.
   - **For D(tB), the expected number of distinct ideas in tB calls:** with 10 lists, D(2B) is 0.99–1.07 of the truth
     from B = 100 on, and D(4B) is 0.89–1.01. With two lists, D(2B) is only 0.82–0.97.
   - **Against KnowSum (N_obs + smoothed Good–Toulmin, k = 8):**
     - At t = 2, the three methods agree (10-list S-DRK, KnowSum, plain Good–Toulmin: 0.96–1.07).
     - At t = 4, KnowSum has a slightly better median but a much wider spread on head-heavy pools.
     - At t = 11, KnowSum's default horizon, S-DRK is stable but low (0.56–0.95). KnowSum is closer in median
       (0.71–1.12) but its 10th percentile can be negative.
6. **GPT-6.2-sol extrapolation check** (`scripts/diagnose_gpt_extrap.py`, `figures/gpt_extrap.png`): same picture as
   Qwen. D(2B) is about 1 for every method. At t = 4 and 11, the 10-list estimate is lower but tighter, and KnowSum's
   spread grows with the budget. The 200-call pool truncates the tail at p = 1/200, which favours Chao-type methods.
7. **Total N from whole pools** (`scripts/estimate_total.py`, `figures/total_N_growth.png`, report section 8).
   - The K-list lower bound is still rising at the full pool size: it grows 30–60% from half the pool to all of it.
     So only lower bounds on N can be reported. Examples at dist < 0.08:
     - Qwen3-4B default: N ≥ 265 on Q1 and N ≥ 1,699 on Q2;
     - GPT-6.2-sol default, Q1: N ≥ 4,919.
   - J = 3 and the δ = 1 sensitivity give 1.1–3.5 times the lower bound.
   - D(2M) agrees within 1–7% across S-DRK, Good–Toulmin and KnowSum.

## Next steps

- Make D(tB) with K ≥ 10 lists and t ≤ 2–4 the primary target. Define the two-model overlap at a common reference
  budget.
- For N, report the K-list J = 2 lower bound together with a sensitivity range over δ, the log odds ratio among the
  types the other lists miss. How to calibrate δ is still open.
- Check the same estimators on the GPT-6.2-sol data (20 ideas per call).

## Reproducing

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Qwen generation and scoring need Apple silicon (MLX). The diagnostics run on CPU from the committed JSON/JSONL
files, once the embeddings are regenerated where a script needs them.
