#!/bin/bash
# Local poller: every 5 minutes copy Colab outputs (partial ones too) to work/, exit when every job has its done marker.
source ~/Downloads/crc_docred_exp2/scripts/colab/env.sh
cd ~/Downloads/crc_primekg_exp3
LLM=(out_llama8_mem.jsonl out_llama8_read.jsonl out_mistral7_read.jsonl)
KGE=(kge_rotate.json kge_complex.json)
mkdir -p work/raw_llm work/kge
for i in $(seq 1 72); do
  ll=$(colab ls -s primekg-llm /content/exp3 2>&1)
  echo "$ll" | grep -q "not found" && { echo "SESSION LOST"; exit 1; }
  kl=$(colab ls -s primekg-llm /content/exp3 2>/dev/null)
  n=0
  for f in "${LLM[@]}"; do
    if echo "$ll" | grep -qx "$f"; then colab download -s primekg-llm /content/exp3/$f work/raw_llm/$f >/dev/null 2>&1; fi
    if echo "$ll" | grep -qx "done_$f"; then n=$((n+1)); fi
  done
  for f in "${KGE[@]}"; do
    if echo "$kl" | grep -qx "done_$f"; then colab download -s primekg-llm /content/exp3/$f work/kge/$f >/dev/null 2>&1; n=$((n+1)); fi
  done
  colab download -s primekg-llm /content/exp3/llm_all.log work/raw_llm/llm_all.log >/dev/null 2>&1
  colab download -s primekg-llm /content/exp3/kge_run.log work/kge/kge_run.log >/dev/null 2>&1
  echo "$(date +%H:%M) done $n of 5 | $(wc -l work/raw_llm/out_*.jsonl 2>/dev/null | tr '\n' ' ')"
  [ "$n" -ge 5 ] && { echo ALL OUTPUTS COLLECTED; exit 0; }
  echo "$ll" | grep -qx done_everything && { echo "CHAIN FINISHED (done $n of 5)"; exit 0; }
  sleep 300
done
echo POLL TIMEOUT
