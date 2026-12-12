#!/bin/bash
# Runs on a Colab VM. Each argument is MODEL,QUERIES_FILE,OUT_FILE; runs them in order (resumable).
set -uo pipefail
cd /content
mkdir -p main
if ! python -c "import vllm" 2>/dev/null; then
  pip install -q vllm 2>&1 | tail -3
fi
for spec in "$@"; do
  IFS=, read -r M Q O <<< "$spec"
  python gen_vllm.py "$M" "$Q" "$O" || echo "FAILED $spec"
done
echo "MAIN DONE"
