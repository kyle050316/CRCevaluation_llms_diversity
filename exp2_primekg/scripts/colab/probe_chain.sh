#!/bin/bash
# Probe scores (after the main chain, same GPU).
cd /content/exp3
gunzip -kf probe_pairs.jsonl.gz
for M in qwen7:Qwen/Qwen2.5-7B-Instruct llama8:unsloth/Llama-3.1-8B-Instruct; do
  k=${M%%:*}; m=${M#*:}
  [ -e done_probe_$k.jsonl ] && continue
  python probe_vllm.py $m probe_pairs.jsonl probe_$k.jsonl > probe_$k.out 2>&1; tail -3 probe_$k.out
  [ -s probe_$k.jsonl ] && touch done_probe_$k.jsonl
done
touch done_probe_all
