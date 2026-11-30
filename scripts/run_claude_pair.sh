#!/bin/zsh
# gpt-6.2-sol vs claude-opus-5-5 overlap data (Q1): poll the Claude batch until it has ended, then
# items -> canonical sentences (Qwen3-4B on MLX, reusing data/gpt_pair's canonical sentences for gpt-6.2-sol)
# -> bge-m3 embeddings -> types at four cuts. Both models' items are clustered together, so type ids are shared.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/claude_pair
LOG=$D/pipeline_steps.log
until [[ -s $D/q1_c55_calls.jsonl ]]; do
  echo "[$(date +%H:%M:%S)]" >> $D/poll.log
  $PY scripts/claude_pair.py status >> $D/poll.log 2>&1
  [[ -s $D/q1_c55_calls.jsonl ]] || sleep 120
done
echo "[$(date +%H:%M:%S)] batch done"
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "CLAUDE_PIPELINE_FAILED at: $*"; exit 1; fi
}
step scripts/claude_pair.py cache
step scripts/prep_items.py --q q1 --out $D/q1_items_src.jsonl --src gpt-6.2-sol:data/gpt_pair/q1_g62_calls.jsonl claude-opus-5-5:$D/q1_c55_calls.jsonl
step scripts/semantic.py canon_items --q q1 --data $D --src $D/q1_items_src.jsonl --cache $D/cache_calls.jsonl:$D/cache_items.jsonl
step scripts/semantic.py embed --q q1 --data $D
step scripts/threshold_types.py --q q1 --data $D --dists 0.08,0.12,0.20,0.25
echo "CLAUDE_PIPELINE_COMPLETE"
