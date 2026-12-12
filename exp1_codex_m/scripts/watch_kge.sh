#!/bin/bash
# Poll the Colab KGE runs (two sessions); download each finished model; exit when all expected models are local.
# Kills only this machine's lingering colab ssh proxy processes (anchored on the Python binary), never shells.
source ~/Downloads/crc_docred_exp2/scripts/colab/env.sh
L=~/Downloads/crc_codex_exp1/work/kge
WANT="ComplEx DistMult ConvE TransE RotatE RESCAL TuckER"
kill_proxy() { pkill -f "^/Library/Frameworks/Python.framework/.*Python -m colab_cli.cli ssh --proxy-mode -s $1 "; }
for i in $(seq 1 60); do
  for s in crc-kge crc-kge2; do
    colab ssh -s $s -- 'cd /content/kge/out && ls *_info.json 2>/dev/null' < /dev/null > $L/.ls_$s.txt 2>&1
    kill_proxy $s
    for f in $(grep _info.json $L/.ls_$s.txt); do
      m=${f%_info.json}
      if [ ! -s $L/${m}_pool_scores.csv ]; then
        colab download -s $s /content/kge/out/${m}_pool_scores.csv $L/${m}_pool_scores.csv > /dev/null 2>&1
        colab download -s $s /content/kge/out/${m}_info.json $L/${m}_info.json > /dev/null 2>&1
        echo "$(date +%H:%M) got $m from $s: $(cat $L/${m}_info.json)"
      fi
    done
  done
  missing=""
  for m in $WANT; do [ -s $L/${m}_pool_scores.csv ] || missing="$missing $m"; done
  if [ -z "$missing" ]; then echo "ALL MODELS LOCAL"; exit 0; fi
  echo "$(date +%H:%M) waiting for:$missing"
  sleep 300
done
echo "watch timed out"
