#!/bin/bash
# Runs on a Colab VM: LLM confidence scores for every pool candidate, Qwen then Llama.
set -uo pipefail
cd /content
mkdir -p scores
if ! python -c "import vllm" 2>/dev/null; then
  pip install -q vllm 2>&1 | tail -3
fi
python score_vllm.py Qwen/Qwen2.5-7B-Instruct score_prompts.jsonl scores/qwen_scores.jsonl || echo "FAILED qwen"
python score_vllm.py unsloth/Llama-3.1-8B-Instruct score_prompts.jsonl scores/llama_scores.jsonl || echo "FAILED llama"
echo "ALL SCORES DONE"
