#!/bin/zsh
# Two-model overlap data (Q1): poll the two gpt_pair batches until both are done, then
# items -> canonical sentences (Qwen3-4B on MLX, reusing the gpt_mech cache) -> bge-m3 embeddings -> types.
# Both models' items are clustered together, so type ids are shared.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/gpt_pair
LOG=$D/pipeline_steps.log
until [[ -s $D/q1_g62_calls.jsonl && -s $D/q1_g54_calls.jsonl ]]; do
  echo "[$(date +%H:%M:%S)]" >> $D/poll.log
  $PY scripts/gpt_pair.py status >> $D/poll.log 2>&1
  [[ -s $D/q1_g62_calls.jsonl && -s $D/q1_g54_calls.jsonl ]] || sleep 60
done
echo "[$(date +%H:%M:%S)] batches done"
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "PAIR_PIPELINE_FAILED at: $*"; exit 1; fi
}
step scripts/gpt_pair.py cache
step scripts/prep_items.py --q q1 --out $D/q1_items_src.jsonl --src gpt-6.2-sol:$D/q1_g62_calls.jsonl gpt-5.4:$D/q1_g54_calls.jsonl
step scripts/semantic.py canon_items --q q1 --data $D --src $D/q1_items_src.jsonl --cache $D/cache_calls.jsonl:$D/cache_items.jsonl
step scripts/semantic.py embed --q q1 --data $D
step scripts/threshold_types.py --q q1 --data $D --dists 0.08,0.12
echo "PAIR_PIPELINE_COMPLETE"
