#!/bin/bash
# Runs on the Colab GPU VM: two KGE builders (after the LLM jobs, same GPU).
set -uo pipefail
cd /content/exp3
python -c "import pykeen" 2>/dev/null || pip install -q pykeen 2>&1 | tail -2
for M in RotatE ComplEx; do
  o=kge_$(echo $M | tr A-Z a-z).json
  [ -e done_$o ] && continue
  python kge_train.py $M $o 30 > kge_$M.out 2>&1; tail -5 kge_$M.out
  [ -s $o ] && touch done_$o
done
echo KGE ALL DONE
