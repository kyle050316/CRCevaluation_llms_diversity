#!/bin/zsh
# Process the gpt-6.2-sol mechanism calls (Q1): waits until the GPT run has finished and the Qwen mechanism
# pipeline has released the GPU, then items -> canonical sentences -> embeddings -> types -> analysis.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/gpt_mech
LOG=$D/pipeline_steps.log
while pgrep -f "gpt_mech.py run" > /dev/null; do sleep 30; done
echo "[$(date +%H:%M:%S)] GPT run finished"
until grep -q "PIPELINE_COMPLETE" data/qwen_mech_progress.log; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU free"
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "GPT_PIPELINE_FAILED at: $*"; exit 1; fi
}
step scripts/gpt_mech_analyze.py prep --mechs default,dom
step scripts/prep_items.py --q q1 --out $D/q1_items_src.jsonl --src gpt-6.2-sol:$D/q1_default_calls.jsonl gpt-6.2-sol-dom:$D/q1_dom_calls.jsonl
step scripts/semantic.py canon_items --q q1 --data $D --src $D/q1_items_src.jsonl
step scripts/semantic.py embed --q q1 --data $D
step scripts/threshold_types.py --q q1 --data $D --dists 0.08,0.12
step scripts/gpt_mech_analyze.py analyze
echo "GPT_PIPELINE_COMPLETE"
