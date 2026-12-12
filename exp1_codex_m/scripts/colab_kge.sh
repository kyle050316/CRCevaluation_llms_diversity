#!/bin/bash
# Runs on a Colab GPU VM: train the KGE families one after another and score the pools.
set -uo pipefail
cd /content/kge
mkdir -p out
python -c "import pykeen" 2>/dev/null || pip install -q pykeen 2>&1 | tail -2
for m in ${MODELS:-ComplEx DistMult TransE RotatE RESCAL ConvE TuckER}; do
  python train_kge.py data out "$m" > "out/log_$m.txt" 2>&1 || echo "FAILED $m"
  grep -h "^DONE" "out/log_$m.txt"
done
echo "ALL KGE DONE"
