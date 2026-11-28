#!/bin/zsh
# Large local Qwen3-4B reference run: 6,400 extra calls per question (streams C1-C4, new seeds),
# pooled with the original 1,600 (A1/B1/A2/B2) -> 8,000 calls per question, all i.i.d.
# Same prompts and sampling as the pilot. One GPU job at a time; no API calls.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/qwen_big
LOG=$D/pipeline_steps.log
mkdir -p $D
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "PIPELINE_FAILED at: $*"; exit 1; fi
}
# Resumable: gen.py keeps finished calls and fills the rest with a new rng seed.
need() { [[ ! -f $1 ]] || [[ $(wc -l < $1) -lt $2 ]]; }
need $D/q1_extra_calls.jsonl 6400 && step scripts/gen.py --question q1 --streams C1,C2,C3,C4 --n_per_stream 1600 --seed 4101 --batch 32 --out $D/q1_extra_calls.jsonl
need $D/q2_extra_calls.jsonl 6400 && step scripts/gen.py --question q2 --streams C1,C2,C3,C4 --n_per_stream 1600 --seed 4202 --batch 32 --out $D/q2_extra_calls.jsonl
for q in q1 q2; do
  step scripts/prep_items.py --q $q --out $D/${q}_items_src.jsonl --src qwen3-4b:data/${q}_r1_calls.jsonl qwen3-4b:$D/${q}_extra_calls.jsonl
done
for q in q1 q2; do
  step scripts/semantic.py canon_items --q $q --data $D --src $D/${q}_items_src.jsonl --cache data/${q}_r1_calls.jsonl:data/${q}_items.jsonl
done
for q in q1 q2; do step scripts/semantic.py embed --q $q --data $D; done
for q in q1 q2; do step scripts/threshold_types.py --q $q --data $D --dists 0.08,0.12; done
for q in q1 q2; do for t in _thr08 _thr12; do step scripts/semantic.py features --q $q --data $D --tag $t; done; done
step scripts/score_logprob.py --data $D --mode full
step scripts/score_logprob.py --data $D --mode title
echo "PIPELINE_COMPLETE"
