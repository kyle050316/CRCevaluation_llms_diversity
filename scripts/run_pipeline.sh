#!/bin/zsh
# Sequential pilot pipeline: exactly one GPU job at a time (machine froze once with concurrent jobs).
# FROM_CLUSTER=1 skips canon/embed (already done).
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
LOG=data/pipeline_steps.log
while pgrep -f "scripts/gen.py" >/dev/null; do sleep 5; done   # wait for generation to finish
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "PIPELINE_FAILED at: $*"; exit 1; fi
}
if [[ -z $FROM_CLUSTER ]]; then
  for q in q1 q2; do step scripts/semantic.py canon --q $q --calls data/${q}_r1_calls.jsonl; done
  for q in q1 q2; do step scripts/semantic.py embed --q $q; done
fi
for q in q1 q2; do step scripts/semantic.py cluster --q $q --think 0; done
for q in q1 q2; do step scripts/semantic.py recheck --q $q; done
for q in q1 q2; do step scripts/semantic.py features --q $q; done
for q in q1 q2; do
  step scripts/estimate.py --q $q
  step scripts/estimate.py --q $q --types _recheck
done
echo "PIPELINE_COMPLETE"
