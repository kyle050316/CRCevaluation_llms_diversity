#!/bin/bash
# Runs on the Colab VM.
# usage: colab_run_lists.sh STAGE QUERIES OUTDIR      STAGE = pilot (500 queries) | main (all; resumes)
set -euo pipefail
STAGE=$1; QUERIES=$2; OUTDIR=$3
cd /content
mkdir -p "$OUTDIR"
if ! python -c "import vllm" 2>/dev/null; then
  pip install -q vllm 2>&1 | tail -3
fi
QWEN=Qwen/Qwen2.5-7B-Instruct
LLAMA=unsloth/Llama-3.1-8B-Instruct   # ungated re-upload of meta-llama/Llama-3.1-8B-Instruct
if [ "$STAGE" = pilot ]; then
  python gen_vllm.py $QWEN "$QUERIES" "$OUTDIR/qwen.jsonl" pilot_ids.txt
  python gen_vllm.py $LLAMA "$QUERIES" "$OUTDIR/llama.jsonl" pilot_ids.txt
else
  python gen_vllm.py $QWEN "$QUERIES" "$OUTDIR/qwen.jsonl"
  python gen_vllm.py $LLAMA "$QUERIES" "$OUTDIR/llama.jsonl"
fi
echo "STAGE $STAGE DONE"
