#!/bin/zsh
# GPU queue after the GPT processing: mechanism-matched canonical log-prob (own condition) for Q1 and Q2,
# then the 30-domain marginal for Q1 domain items. One GPU job at a time.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/qwen_mech
LOG=$D/own_steps.log
until grep -qE "GPT_PIPELINE_COMPLETE|GPT_PIPELINE_FAILED" data/gpt_mech/progress.log 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU free"
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "OWN_FAILED at: $*"; exit 1; fi
}
step scripts/score_logprob_own.py --data $D --qs q1,q2
echo "OWN_COMPLETE"
step scripts/score_logprob_own.py --data $D --qs q1 --marginal
echo "MARGINAL_COMPLETE"
