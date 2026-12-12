#!/bin/bash
# One GPU, sequential: LLM generations first, then the KGE builders.
cd /content/exp3
for f in prompts_read prompts_mem prompts_mem_wide; do [ -s $f.jsonl.gz ] && gunzip -kf $f.jsonl.gz; done
bash llm_all.sh > llm_all.log 2>&1
bash kge_run.sh > kge_run.log 2>&1
touch done_everything
