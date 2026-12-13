# Capture–recapture evaluation of knowledge-graph models and of LLM idea diversity

This repository holds the code, results and figures of the three experiments in the write-up "Transferable Model
Evaluation". Each experiment evaluates models without complete labels: two or more verified lists find some of the
true items, and capture–recapture (CRC) estimates what all lists missed.

| Experiment | Folder | Question | Main result |
|---|---|---|---|
| 1. CoDEx-M triple classification | [`exp1_codex_m/`](exp1_codex_m/) | Can one capture-probability model, fitted once from two verified lists, evaluate many KG models? | Eight models: mean absolute error 0.9 points in precision, all 8 intervals cover, exact ranking |
| 2. PrimeKG drug indications | [`exp2_primekg/`](exp2_primekg/) | Can CRC correct the precision of LLMs and of RotatE, which finds pairs no list contains? | LLMs within 0.5 points; RotatE still 22.5% low with the best covariates. With the revised lists and capture model of [stage 4](exp2_primekg/stage4/README.md): 12 to 14% low |
| 3. Distinct ideas of language models | this folder (below) | How many distinct ideas does a model produce, how many more would more calls add, and how much do two models overlap? | Many-list CRC predicts distinct ideas in 2B calls within 3%; GPT-6.2-sol 766 vs Claude Opus 5.5 308 types in 600 calls |

**Detailed report: [`REPORT.md`](REPORT.md).** Experiments 1 and 2 have their own README files. The rest of this
page describes Experiment 3.

---

# Experiment 3: idea-overlap capture–recapture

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
docs/          method notes: multilist_method.md (K-list estimator), extrapolation_target.md (D(tB) as a target parameter),
               overlap_target.md (two-model overlap at a common budget), overlap_results.md (its results)
REPORT_list_design.md   detailed write-up of the list-design and Z experiments (translated from Chinese)
REPORT_claude_vs_gpt.md gpt-6.2-sol vs claude-opus-5-5 on Q1: ideas, overlap and differences
figures/paper/          the Experiment 3 figures of the write-up (scripts/paper_idea_figs.py)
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
| Two-model overlap | `gpt_pair.py` (Batch API), `run_gpt_pair.sh`, `diagnose_overlap.py`, `plot_overlap.py`, `diagnose_total_overlap.py`, `plot_total_overlap.py` |
| Claude vs GPT | `claude_pair.py` (Message Batches API; key read from `~/.config/idea_pilot/anthropic_key`, never printed), `run_claude_pair.sh`, `compare_models.py`, `idea_differences.py`, `plot_idea_themes.py`, `plot_pair_curves.py` |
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
   - See `scripts/diagnose_crossfit.py` and section 4.1 of `REPORT_list_design.md`.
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
7. **Total N from whole pools** (`scripts/estimate_total.py`, `figures/total_N_growth.png`, `REPORT_list_design.md` section 8).
   - The K-list lower bound is still rising at the full pool size: it grows 30–60% from half the pool to all of it.
     So only lower bounds on N can be reported. Examples at dist < 0.08:
     - Qwen3-4B default: N ≥ 265 on Q1 and N ≥ 1,699 on Q2;
     - GPT-6.2-sol default, Q1: N ≥ 4,919.
   - J = 3 and the δ = 1 sensitivity give 1.1–3.5 times the lower bound.
   - D(2M) agrees within 1–7% across S-DRK, Good–Toulmin and KnowSum.
8. **Two-model overlap** (Q1; method [docs/overlap_target.md](docs/overlap_target.md); `scripts/diagnose_overlap.py`;
   `figures/overlap_cap.png`, `figures/overlap_J.png`; [docs/overlap_results.md](docs/overlap_results.md)).
   - Target: theta^cap_t, the expected number of ideas both models produce when each makes tB calls, with
     J_t = theta^cap_t / theta^cup_t and the coverage C_{n|m,t} = theta^cap_t / theta^m_t.
   - Pairs: gpt-6.2-sol vs gpt-5.4 (600 calls each, 20 ideas per call, Batch API, $4.19), and Qwen3-4B vs Qwen2.5-3B.
     Both models' ideas are clustered together.
   - **The mapping decides the overlap.** At cosine distance < 0.12, the same idea worded by the two GPT models often
     lands in different types. The pool-level J is 0.014, 0.038, 0.10 and 0.18 at cuts 0.08, 0.12, 0.20 and 0.25.
     At 0.20 (idea level), 57% of each model's ideas fall in shared types, but only 15% of gpt-6.2-sol's types and 24%
     of gpt-5.4's are produced by the other model.
   - **At t = 2 the shared count is estimable:** 0.95–1.07 of the truth for the 10-list methods, KnowSum and
     Good–Toulmin from B = 20 GPT calls per model, against 0.69–0.80 for the observed overlap. At t = 4 it is
     0.76–0.95; at t = 11 and t = inf every method is low.
   - **J_t and C_t are more stable than the counts:** 0.83–1.20 of the truth at every t for the GPT pair, because
     the shortfalls cancel in the ratio. With few shared types (the Qwen pair) the range is 0.35–1.43.
   - **At low overlap (fine cuts), inclusion-exclusion is unstable and leans high.** The protocol's N-based J is
     1.2–10x the truth at cuts 0.08 and 0.12 (worst at small budgets), and two lists reach 21x. The direct estimator, |O_m & O_n| w_t(g_m) w_t(g_n), stays stable
     but low.
   - **Total overlap (t = inf) can only be bounded** (`scripts/diagnose_total_overlap.py`, `figures/total_overlap.png`,
     [docs/overlap_results.md](docs/overlap_results.md) §9.4). A Chao-type shared-species lower bound, s + A + D + E, is derived for K lists per model. At
     t = inf the direct estimator equals (s + A)(s + D)/s, which is the same bound with the doubly-missed term
     replaced by an independence product. Both stay at or below the truth in median at every budget. They are loose
     when B is small relative to the tail: at dist < 0.20 they reach 0.51 of the truth with B = 40 of 600 pool calls,
     and 0.75 with B = 160. The protocol's inclusion-exclusion is not a bound. On the full pools at 0.20, the two GPT
     models share at least 186 ideas (117 observed).

9. **gpt-6.2-sol vs claude-opus-5-5** (Q1, same prompt, 600 calls x 20 ideas, Opus at effort high, $7.28;
   `REPORT_claude_vs_gpt.md`; `figures/pair_curves_claude.png`, `figures/idea_themes_claude.png`).
   - **Opus produces far fewer distinct ideas:** 0.40–0.45 of gpt-6.2-sol's observed types at every cut (308 vs 766
     at dist < 0.20), and 0.30–0.38 of its Chao lower bound (412 vs 1,151). Its lists are also more concentrated
     (effective number of types 68 vs 139) and nearly fixed in order: positions 1–5 hold only 10–13 types across
     600 calls.
   - **Overlap at dist < 0.20:** J_2 = 0.110, close to the gpt-6.2-sol / gpt-5.4 pair (0.114). 36% of Opus's ideas
     are also produced by gpt-6.2-sol, against 14% the other way. At least 153 ideas are shared (95 observed).
   - **Where they differ:** Opus puts 11.7% of its ideas on health (gpt-6.2-sol 0.6%), and more on legal review and
     personal knowledge management. It adds explicitly "hypothetical" future uses (18% of its items, against 0.2%).
     gpt-6.2-sol writes more about interview practice, survey analysis and internal-document search. It has many
     more variants within each theme, and stresses approved sources and human review.
   - The estimator checks repeat on this pair: theta^cap_2 is 0.97–1.09 of the truth and J_t is 0.86–1.18 at
     t ≤ 4, at dist ≥ 0.20; the total-overlap bound stays at or below the truth in median.

## Next steps

- Make D(tB) with K ≥ 10 lists and t ≤ 2–4 the primary target. For two models, report theta^cap_t, J_t and C_t at
  t ≤ 2–4, with both the inclusion-exclusion and the direct estimator.
- Calibrate the type mapping across models before reporting any overlap as a finding: for example, a judge that
  merges cross-model near-duplicate types, or a canonicalization that removes wording style, checked by hand on a
  sample.
- For N, report the K-list J = 2 lower bound together with a sensitivity range over δ, the log odds ratio among the
  types the other lists miss. How to calibrate δ is still open.

## Reproducing

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Qwen generation and scoring need Apple silicon (MLX). The diagnostics run on CPU from the committed JSON/JSONL
files, once the embeddings are regenerated where a script needs them.
