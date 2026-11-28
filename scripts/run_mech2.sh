#!/bin/zsh
# List-B mechanisms (local GPU, no API calls). Per question: 4,000 calls with random-domain
# prompts (dom, D1-D4), 4,000 with persona system prompts (per, P1-P4) and 4,000 from another model,
# Qwen2.5-3B-Instruct, with the default prompt (mod, M1-M4), pooled with the
# 8,000 default calls; joint canonicalization (default items reused from data/qwen_big), embedding and
# clustering; core-sentence log-prob (reused for default items) and canonical-sentence log-prob.
# Q1 runs completely before Q2. One GPU job at a time; resumable.
cd "$(dirname "$0")/.."
PY=(.venv/bin/python -I)
D=data/qwen_mech
LOG=$D/pipeline_steps.log
mkdir -p $D
step() {
  echo "[$(date +%H:%M:%S)] START $*"
  nice -n 10 $PY "$@" > >(grep --line-buffered -v -E "Fetching|Redirects|[Ww]arn|Loading weights" >> $LOG) 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] DONE rc=$rc $*"
  if [[ $rc -ne 0 ]]; then echo "PIPELINE_FAILED at: $*"; exit 1; fi
}
need() { [[ ! -f $1 ]] || [[ $(wc -l < $1) -lt $2 ]]; }
typeset -A SEED_DOM SEED_PER
SEED_DOM=(q1 5101 q2 5303); SEED_PER=(q1 5202 q2 5404); typeset -A SEED_MOD; SEED_MOD=(q1 5505 q2 5606)
for q in q1 q2; do
  need $D/${q}_dom_calls.jsonl 4000 && step scripts/gen_mech.py --question $q --mech dom --streams D1,D2,D3,D4 --n_per_stream 1000 --seed $SEED_DOM[$q] --out $D/${q}_dom_calls.jsonl
  need $D/${q}_per_calls.jsonl 4000 && step scripts/gen_mech.py --question $q --mech per --streams P1,P2,P3,P4 --n_per_stream 1000 --seed $SEED_PER[$q] --out $D/${q}_per_calls.jsonl
  need $D/${q}_mod_calls.jsonl 4000 && step scripts/gen.py --model Qwen/Qwen2.5-3B-Instruct --question $q --streams M1,M2,M3,M4 --n_per_stream 1000 --seed $SEED_MOD[$q] --batch 32 --out $D/${q}_mod_calls.jsonl
  cat data/${q}_r1_calls.jsonl data/qwen_big/${q}_extra_calls.jsonl > $D/${q}_default_calls.jsonl
  step scripts/prep_items.py --q $q --out $D/${q}_items_src.jsonl --src qwen3-4b:$D/${q}_default_calls.jsonl qwen3-4b-dom:$D/${q}_dom_calls.jsonl qwen3-4b-per:$D/${q}_per_calls.jsonl qwen2.5-3b:$D/${q}_mod_calls.jsonl
  step scripts/semantic.py canon_items --q $q --data $D --src $D/${q}_items_src.jsonl --cache $D/${q}_default_calls.jsonl:data/qwen_big/${q}_items.jsonl
  step scripts/semantic.py embed --q $q --data $D
  step scripts/threshold_types.py --q $q --data $D --dists 0.08,0.12
  step scripts/score_logprob.py --data $D --qs $q --mode title --reuse data/qwen_big
  step scripts/score_logprob.py --data $D --qs $q --mode canon
  cp data/qwen_big/${q}_modes.json data/qwen_big/${q}_modes_emb.npy $D/
  echo "QUESTION_COMPLETE $q"
done
echo "PIPELINE_COMPLETE"
