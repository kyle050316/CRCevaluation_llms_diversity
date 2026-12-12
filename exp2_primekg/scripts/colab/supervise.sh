#!/bin/bash
# Local supervisor: keeps one Colab L4 session running the chain; on session loss it recreates the session,
# re-uploads inputs plus partial outputs, and relaunches (every job resumes). Exits when the chain is done.
source ~/Downloads/crc_docred_exp2/scripts/colab/env.sh
cd ~/Downloads/crc_primekg_exp3
S=primekg-llm; R=/content/exp3; SP=${SCRATCH_DIR:-$PWD/work/colab_scratch}   # local folder for logs and copied outputs
OUTS=(out_llama8_read.jsonl out_mistral7_read.jsonl)
KGE=(kge_rotate.json kge_complex.json)
INPUTS="scripts/colab/gen_vllm.py scripts/colab/llm_all.sh scripts/colab/kge_run.sh scripts/colab/kge_train.py scripts/colab/all_one_gpu.sh work/prompts_read.jsonl.gz work/kge/train.tsv.gz work/kge/heldout.json"
attach() {  # keep one client connected; the kernel prints a heartbeat every 20 s
  colab exec -s $S --timeout 0 -f scripts/colab/run_chain.py > work/chain_client.log 2>&1 &
  CLIENT=$!
}
start() {
  if colab ls -s $S $R 2>&1 | grep -q "not found"; then
    for t in 1 2 3 4 5 6; do colab new -s $S --gpu L4 >/dev/null 2>&1 && break; echo "$(date +%H:%M) L4 unavailable, retry"; sleep 120; done
  fi
  colab exec -s $S -f $SP/mk.py >/dev/null 2>&1
  for f in $INPUTS; do colab upload -s $S $f $R/$(basename $f) >/dev/null 2>&1 || echo "upload failed $f"; done
  for f in "${OUTS[@]}"; do
    [ -s work/raw_llm/$f ] && colab upload -s $S work/raw_llm/$f $R/$f >/dev/null 2>&1
    [ -e work/raw_llm/done_$f ] && { touch $SP/done_$f; colab upload -s $S $SP/done_$f $R/done_$f >/dev/null 2>&1; }
  done
  for f in "${KGE[@]}"; do [ -s work/kge/$f ] && { touch $SP/done_$f; colab upload -s $S $SP/done_$f $R/done_$f >/dev/null 2>&1; }; done
  attach
  echo "$(date +%H:%M) session started and chain launched"
}
restarts=0
start
for i in $(seq 1 120); do
  sleep 300
  kill -0 $CLIENT 2>/dev/null || { echo "$(date +%H:%M) client dropped, reattaching"; attach; }
  ll=$(colab ls -s $S $R 2>&1)
  if echo "$ll" | grep -q "not found"; then
    restarts=$((restarts+1)); echo "$(date +%H:%M) SESSION LOST (restart $restarts)"
    [ $restarts -gt 6 ] && { echo "TOO MANY RESTARTS"; exit 1; }
    kill $CLIENT 2>/dev/null; start; continue
  fi
  for f in "${OUTS[@]}"; do
    echo "$ll" | grep -qx "$f" && colab download -s $S $R/$f work/raw_llm/$f >/dev/null 2>&1
    echo "$ll" | grep -qx "done_$f" && touch work/raw_llm/done_$f
  done
  for f in "${KGE[@]}"; do
    echo "$ll" | grep -qx "done_$f" && [ ! -s work/kge/$f ] && colab download -s $S $R/$f work/kge/$f >/dev/null 2>&1
  done
  colab download -s $S $R/kge_run.log work/kge/kge_run.log >/dev/null 2>&1
  n=$(ls work/raw_llm/done_* 2>/dev/null | wc -l | tr -d ' '); k=$(ls work/kge/kge_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date +%H:%M) llm done $n/2, kge $k/2 | $(wc -l work/raw_llm/out_*read.jsonl 2>/dev/null | tr '\n' ' ')"
  if echo "$ll" | grep -qx done_everything; then echo "CHAIN FINISHED"; exit 0; fi
done
echo "SUPERVISOR TIMEOUT"
