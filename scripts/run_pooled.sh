#!/bin/zsh
# Pooled semantic mapping (Qwen3-4B b=1 + GPT-5.4 b=1/5/10) and per-model estimates.
# One GPU job at a time. Judge: bge-m3 retrieval + Qwen3-4B (no thinking, prefilled answer).
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/pooled
LOG=$D/pipeline_steps.log
mkdir -p $D
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "PIPELINE_FAILED at: $*"; exit 1; fi
}
step scripts/prep_items.py --q q1 --out $D/q1_items_src.jsonl --src \
  qwen3-4b:data/q1_r1_calls.jsonl gpt-5.4:data/gpt54/q1_b1_r1_calls.jsonl \
  gpt-5.4:data/gpt54/q1_b5_r1_calls.jsonl gpt-5.4:data/gpt54/q1_b10_r1_calls.jsonl
step scripts/prep_items.py --q q2 --out $D/q2_items_src.jsonl --src \
  qwen3-4b:data/q2_r1_calls.jsonl gpt-5.4:data/gpt54/q2_b1_r1_calls.jsonl
step scripts/semantic.py canon_items --q q1 --data $D --src $D/q1_items_src.jsonl --cache data/q1_r1_calls.jsonl:data/q1_items.jsonl
step scripts/semantic.py canon_items --q q2 --data $D --src $D/q2_items_src.jsonl --cache data/q2_r1_calls.jsonl:data/q2_items.jsonl
for q in q1 q2; do step scripts/semantic.py embed --q $q --data $D; done
for q in q1 q2; do step scripts/semantic.py cluster --q $q --data $D --think 0; done
for q in q1 q2; do step scripts/semantic.py features --q $q --data $D; done
for q in q1 q2; do step scripts/threshold_types.py --q $q --data $D --dists 0.05,0.08,0.12,0.20; done
for q in q1 q2; do for t in _thr05 _thr08 _thr12 _thr20; do step scripts/semantic.py features --q $q --data $D --tag $t; done; done
for t in "" _thr05 _thr08 _thr12 _thr20; do
  for m in qwen3-4b gpt-5.4; do step scripts/estimate.py --data $D --q q1 --types "$t" --model $m --b 1; done
  step scripts/estimate.py --data $D --q q1 --types "$t" --model gpt-5.4 --b 5
  step scripts/estimate.py --data $D --q q1 --types "$t" --model gpt-5.4 --b 10
  for m in qwen3-4b gpt-5.4; do step scripts/estimate.py --data $D --q q2 --types "$t" --model $m --b 1; done
done
echo "PIPELINE_COMPLETE"
