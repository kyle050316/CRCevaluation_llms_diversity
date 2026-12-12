#!/bin/bash
# Runs on the Colab GPU VM. Memory-only generations: the Qwen-7B list and the LLM builders.
set -uo pipefail
cd /content/exp3
python -c "import vllm" 2>/dev/null || pip install -q vllm 2>&1 | tail -2
run() { python gen_vllm.py "$1" "$2" "$3" "${4:-2048}" 2>&1 | grep -v -i "warn" | tail -4; wc -l "$3"; }
run Qwen/Qwen2.5-7B-Instruct prompts_mem.jsonl out_qwen7_mem.jsonl
run Qwen/Qwen2.5-14B-Instruct-AWQ prompts_mem.jsonl out_qwen14_mem.jsonl
run Qwen/Qwen2.5-14B-Instruct-AWQ prompts_mem_wide.jsonl out_qwen14_wide.jsonl
run unsloth/Llama-3.1-8B-Instruct prompts_mem.jsonl out_llama8_mem.jsonl
echo MEM DONE
