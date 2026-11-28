#!/bin/zsh
# After run_qwen_big.sh: extra Z sources (GPU, one at a time; a failed feature step is skipped),
# then diagnostics (CPU, parallel) and figures. Waits for the big pipeline to finish.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/qwen_big
LOG=$D/pipeline_steps.log
while pgrep -f "zsh scripts/run_qwen_big.sh" > /dev/null; do sleep 30; done
if ! grep -q PIPELINE_COMPLETE $D/pipeline_progress.log; then echo "BIG_PIPELINE_NOT_COMPLETE"; exit 1; fi
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  return $rc
}
step scripts/verbal_prob.py --data $D --qs q1,q2 --tags _thr12,_thr08 || echo "SKIPPED verbal"
step scripts/mc_pref.py --data $D --qs q1,q2 --tags _thr12,_thr08 || echo "SKIPPED mcpref"
step scripts/modes.py gen --data $D && step scripts/modes.py embed --data $D || echo "SKIPPED modes"
step scripts/diagnose_big.py --data $D --jobs 8 || { echo "AFTER_FAILED diagnose"; exit 1; }
step scripts/plot_big.py --data $D || { echo "AFTER_FAILED plot"; exit 1; }
echo "AFTER_COMPLETE"
