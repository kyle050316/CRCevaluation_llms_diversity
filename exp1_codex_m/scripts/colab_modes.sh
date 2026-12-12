#!/bin/bash
# Runs on the Colab VM after the v2 pilot: text-only / memory-only lists for both models.
# usage: colab_modes.sh IDS_FILE OUTDIR   (IDS_FILE may be "all")
set -uo pipefail
IDS=$1; OUTDIR=$2
cd /content
while ! grep -a -q -E "STAGE pilot DONE|STAGE main DONE" /content/pilot_v2.log 2>/dev/null; do sleep 10; done
mkdir -p "$OUTDIR"
EXTRA=""; [ "$IDS" != all ] && EXTRA="$IDS"
for M in Qwen/Qwen2.5-7B-Instruct unsloth/Llama-3.1-8B-Instruct; do
  TAG=$(echo $M | sed 's#.*/##' | cut -d- -f1 | tr A-Z a-z)
  for MODE in text mem; do
    python gen_vllm.py $M queries_$MODE.jsonl "$OUTDIR/${TAG}_${MODE}.jsonl" $EXTRA
  done
done
echo "MODES DONE"
