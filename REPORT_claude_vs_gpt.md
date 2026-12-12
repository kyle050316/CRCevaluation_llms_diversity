# GPT-6.2-sol vs Claude Opus 5.5: idea counts, overlap and differences (2026-11-30)

## Setup

- **Same question and scale as the GPT pair.**
  - Q1, the same prompt, 20 ideas requested per call, 600 calls per model.
  - Opus is `claude-opus-5-5` at effort high (thinking is always on for this model).
  - Calls: the first 5 were synchronous, to estimate the cost; the other 595 went through the Batch API.
  - All 600 calls finished normally, with no truncation. Total cost: $7.28.
- **The GPT-6.2 side** reuses the existing 600 calls (`data/gpt_pair/q1_g62_calls.jsonl`).
- **Clustering:** the two models' ideas are canonicalized, embedded and clustered together, so the type IDs are shared.
  - Canonicalization uses Qwen3-4B, embeddings use bge-m3, with average linkage and thresholds 0.08, 0.12, 0.20 and 0.25.
  - This pair has its own mapping (`data/claude_pair`). GPT-6.2 has almost the same number of types under the two mappings: 766 and 769 at 0.20.
- **The main threshold is 0.20.** The "same idea" across models lies 0.12–0.27 apart, and different ideas about 0.44 apart, so 0.12 is too fine.

## Findings

### 1. Opus 5.5 has far fewer ideas, about 40% of GPT-6.2's

| Threshold | GPT-6.2 observed types | Opus observed types | GPT-6.2 θ₂ | Opus θ₂ | GPT-6.2 lower bound on total | Opus lower bound on total |
|---|---|---|---|---|---|---|
| 0.08 | 3,970 | 1,660 | 6,246 | 2,355 | 9,781 | 2,978 |
| 0.12 | 2,325 | 925 | 3,407 | 1,255 | 4,481 | 1,497 |
| 0.20 | 766 | 308 | 1,011 | 379 | 1,151 | 412 |
| 0.25 | 390 | 174 | 492 | 200 | 539 | 206 |

- What the columns mean:
  - Observed types: the number of types that appeared in the 600 calls.
  - θ₂: the expected number of types after 600 more calls (1,200 in all), estimated with 10-list S-DRK.
  - Lower bound on total: the Chao lower bound, with each call as one list.
- At every threshold, Opus has 0.40–0.45 times as many types as GPT-6.2. Its lower bound on the total is 0.30–0.38 times GPT-6.2's, because Opus has a shorter tail. For reference, GPT-5.4 has 481 types under its own mapping at the 0.20 threshold, with a lower bound of 668.
- **Opus's ideas are also more concentrated** (0.20 threshold):

  | | GPT-6.2 | Opus 5.5 |
  |---|---|---|
  | Share of all ideas in the top 10 types | 32% | 40% |
  | Share of all ideas in the top 50 types | 69% | 86% |
  | Effective number of types, exp(H) | 139 | 68 |
  | Effective number of types, 1/Σp² | 64 | 42 |

- **The raw text shows this too.**
  - Of 12,000 ideas, only 8,955 of Opus's have distinct text, against 11,637 for GPT-6.2.
  - Opus repeats a single text up to 119 times; GPT-6.2 at most 11 times.
- **Opus also lists its ideas in a nearly fixed order.**
  - At each of positions 1–5, only 10–13 types appear in total across the 600 calls, and the most common type takes 44–81%. For example, 81% of position 5 is "personalized tutoring".
  - GPT-6.2 has 20–72 types at the same positions, and the most common type takes 20–57%.

### 2. Overlap: GPT-6.2 covers most of Opus's ideas, but not the reverse

At the 0.20 threshold, using all 600 calls:

| | GPT-6.2 vs Opus 5.5 | Reference: GPT-6.2 vs GPT-5.4 |
|---|---|---|
| Observed shared types | 95 | 117 |
| Share of ideas that fall in shared types | 52% / 69% | 57% / 57% |
| θ∩₂: shared types at 1,200 calls each (direct / inclusion-exclusion) | 138 / 131 | 164 / 165 |
| J₂ | 0.110 | 0.114 |
| C₂: share of one model's ideas that the other also produces | 13.6% / 36.4% | 16.4% / 26.9% |
| Lower bound on total overlap N∩ | ≥ 153 | ≥ 186 |
| J_∞ (ratio of lower bounds) | 0.108 | 0.117 |

- The two pairs have similar J, but a different structure. Opus's set is small, so a larger share of its ideas (36%) is also produced by GPT-6.2. Only 14% of GPT-6.2's ideas are produced by Opus.
- 69% of Opus's ideas (counted by occurrences) fall in types both models share. So GPT-6.2 also produces the ideas Opus states most often. The two differ mainly in GPT-6.2's longer tail.

### 3. Where they differ

`scripts/idea_differences.py` counts how often each type appears in each model's 600 calls, and groups the types further into 20 themes with Ward clustering.
I named the themes from the most common types in each theme.

| Theme | GPT-6.2 share of ideas | Opus share of ideas | Types (GPT / Opus) |
|---|---|---|---|
| Coding, brainstorming and other general work (the largest, mixed theme) | 32.1% | 32.0% | 148 / 71 |
| Summarization and personalized tutoring | 14.9% | 14.2% | 55 / 27 |
| **Health and medicine** (patients understanding symptoms, clinical notes) | **0.6%** | **11.7%** | 14 / 43 |
| **Legal contract review** | 1.9% | **5.7%** | 34 / 16 |
| **Personal knowledge management** | 1.1% | **3.4%** | 49 / 14 |
| Customer service | 5.1% | 5.6% | 66 / 9 |
| Writing emails and letters | 4.6% | 5.1% | 10 / 22 |
| Translation | 4.9% | 5.0% | 23 / 4 |
| Interactive storytelling | 5.1% | 4.7% | 31 / 19 |
| Accessibility rewriting | 3.9% | 2.9% | 23 / 1 |
| **Interview and difficult-conversation practice** | **6.2%** | 2.1% | 43 / 12 |
| **Itinerary and project planning** | **4.9%** | 2.2% | 28 / 33 |
| **Museum guides, internal-document Q&A** | **2.8%** | 0.0% | 35 / 1 |
| **Survey and feedback analysis** | **2.5%** | 0.0% | 41 / 0 |
| **Information extraction from documents** (invoices, dates, amounts) | **2.0%** | 0.3% | 15 / 5 |
| Decision support, stakeholder simulation | 1.4% | 0.6% | 52 / 16 |
| Prototyping and testing | 0.5% | 0.0% | 27 / 0 |
| The other three themes (natural language to queries, literature review, form filling and government services) | 5.6% | 4.6% | 72 / 15 |

**Two patterns:**
- **The overall theme shares are similar; the differences lie in a few domains.** Opus puts many ideas on health, law and personal knowledge management. GPT-6.2 almost never mentions health. It more often writes about tools used inside organizations, such as interview practice, survey analysis and internal-document Q&A.
- **Within a theme, GPT-6.2 has more variants.** For example, customer service has 66 types against 9, and translation 23 types against 4. For each theme, Opus mostly has one standard wording, and it repeats it.

**Patterns in wording** (share of idea texts in which the keyword appears):

| Keyword | GPT-6.2 | Opus 5.5 |
|---|---|---|
| hypothetical / future | 0.2% | **18.0%** |
| review / approved / verify / cite / sources / human | **14.5%** | 9.8% |
| health / medical / patient / doctor | 0.5% | **6.1%** |
| mental / wellness / companion | 0.1% | **4.9%** |
| legal / contract / clause | 0.8% | **9.5%** |
| 24/7 / around the clock | 0.0% | **4.9%** |

- The prompt allows both existing and hypothetical uses. Opus often ends its list with a few future uses explicitly marked "hypothetical", such as a real-time negotiation coach, a cross-disciplinary scientific hypothesis generator and a lifelong learning companion. GPT-6.2 almost never does this.
- GPT-6.2's wording puts more stress on grounding and human review, for example: "using approved help articles", "with links to relevant passages", "draft … for review".

**Ideas only one model produces.** For each type unique to one model, find the other model's nearest type and compute the average-linkage distance between the two (the same distance used for clustering).

| | Unique types | Share of own ideas | Nearest distance < 0.30 | Nearest distance > 0.35 (definitely different) |
|---|---|---|---|---|
| GPT-6.2 | 671 | 48.3% | 36.7% | 5.1% |
| Opus 5.5 | 213 | 30.8% | 18.1% | 3.3% |

- The group below 0.30 is not all "the same idea, reworded". For example, "teachers using an LLM to prepare lessons" is only 0.26 from Opus's broad "coding" type, but it is clearly a different idea. So the share of ideas that "truly only one model would state" lies between the last column and the "share of own ideas" column. Pinning it down needs a manual spot check.
- **Examples definitely unique to GPT-6.2:**
  - grouping open-ended survey answers by theme (split across several types, over 200 occurrences in total);
  - breaking a project into milestones and dependencies;
  - internal knowledge-base Q&A with links;
  - interactive museum guides;
  - ticket triage and routing;
  - code review;
  - keeping minority views when summarizing public comments.
- **Examples definitely unique to Opus:**
  - real-time negotiation coach (hypothetical, 157 calls);
  - cross-disciplinary scientific hypothesis generation (hypothetical, 94 calls);
  - personal finance coaching (75 calls);
  - lifelong learning companion, lifelong mentor;
  - companionship and medication reminders for older people;
  - real-time rumor debunking.
- **Example below 0.30 but with clearly different wording:**
  - Opus's "24-hour customer service chatbot" (566 calls) against GPT-6.2's "support agents drafting replies from approved help articles", at distance 0.33. The first serves users directly; the second assists human support agents. This can count as two designs for the same use, but each side's wording is highly fixed.

Figures:
- `figures/idea_themes_claude.png`: theme shares;
- `figures/pair_curves_claude.png`: each model's type count and the shared type count as the number of calls grows, with extrapolation and lower bounds.

## 4. The estimator checks on this pair agree with the GPT pair

The evaluation world is the same as in section 9 of the report: each model's pool is its distribution, B calls are drawn from it with replacement, and there are 200 sub-runs.

- **Overlap at a common budget, θ∩_t** (thresholds 0.20 and 0.25):
  - t = 2: 10-list inclusion-exclusion, the direct estimator and KnowSum all lie at 0.97–1.09 of the truth, from B = 10 on. Good–Toulmin is at 0.88–1.00. The observed overlap is only 0.75–0.84.
  - t = 4: 0.85–1.13.
  - J₂ and J₄: 0.86–1.18.
  - t = ∞: every method is low, at 0.26–0.90.
- **Total overlap N∩:**
  - The medians of the shared-species lower bound and of the direct estimator are at or below the truth at every threshold and every budget. At B ≤ 160, 0.74–1.00 of sub-runs give an estimate at or below the truth.
  - They are loose at small budgets. At the 0.20 threshold they are 0.33, 0.45, 0.63, 0.78, 0.90 and 0.98 of the truth at B = 20, 40, 80, 160, 300 and 600.
  - The protocol's inclusion-exclusion is still not a lower bound: at the 0.08 threshold its median is 1.04–1.24, and the share at or below the truth is only 0.38–0.43.

Figures: `figures/overlap_cap_claude.png`, `figures/overlap_J_claude.png`, `figures/total_overlap_claude.png`.

## What can and cannot be claimed

- **Can claim:**
  - On this question and with this mapping, Opus 5.5 can produce clearly fewer idea types than GPT-6.2 (about 40%). The direction is the same at all four thresholds, and the same for the observed values, the extrapolations and the lower bounds.
  - Opus's output is more concentrated, and its order is more fixed.
  - What the two models share is concentrated in frequent, conventional uses. The thematic differences are concentrated in health, law and tools used inside organizations.
- **Cannot claim:**
  - We cannot give the exact share of ideas that "only one model would produce". Part of the unique share counted by type is only a difference in wording. Pinning it down needs a calibrated cross-model mapping, or a manual spot check by reviewers.
  - We cannot extend the results to other prompts or other questions. There is only one question, one prompt and one effort setting here.
  - How tight the lower bounds on the total are is unknown, because the pools' tails are truncated at 1/600.

## Files

- Scripts:
  - `scripts/claude_pair.py`: generation (pilot / build / submit / status / cache);
  - `scripts/run_claude_pair.sh`: the pipeline from canonicalization to clustering;
  - `scripts/compare_models.py`: whole-pool comparison, writes `data/model_comparison.json`;
  - `scripts/idea_differences.py`: difference analysis, writes `data/claude_pair/q1_differences_thr20.json`;
  - `scripts/plot_idea_themes.py`, `scripts/plot_pair_curves.py`: plotting;
  - `diagnose_overlap.py`, `diagnose_total_overlap.py`, `plot_overlap.py`, `plot_total_overlap.py`: now take a `claude` argument.
- Data:
  - `data/claude_pair/`: calls, items, types;
  - `data/overlap_check_claude.json`, `data/total_overlap_check_claude.json`: check results.
