#!/bin/bash
# Runs on the Colab GPU VM. Remaining LLM runs; each resumes from a partial output and skips when done.
set -uo pipefail
cd /content/exp3
python -c "import vllm" 2>/dev/null || pip install -q vllm 2>&1 | tail -2
run() { [ -e "done_$3" ] && return; python gen_vllm.py "$1" "$2" "$3" "$4" 2>&1 | grep -v -i "warn" | tail -4; wc -l "$3"; touch "done_$3"; }
run unsloth/Llama-3.1-8B-Instruct prompts_read.jsonl out_llama8_read.jsonl 8192
run unsloth/mistral-7b-instruct-v0.3 prompts_read.jsonl out_mistral7_read.jsonl 8192
echo ALL LLM DONE
