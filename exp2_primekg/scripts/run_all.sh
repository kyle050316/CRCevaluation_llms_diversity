#!/bin/bash
# Parse every collected output into lists / builders, then run the CRC settings.
set -e
cd ~/Downloads/crc_primekg_exp3
PY=".venv/bin/python -I"
R=work/raw_llm
# lists
$PY scripts/parse_llm.py $R/out_qwen7_mem.jsonl work/lists/QM.json
[ -s $R/out_llama8_read.jsonl ] && $PY scripts/parse_llm.py $R/out_llama8_read.jsonl work/lists/LR.json
[ -s $R/out_mistral7_read.jsonl ] && $PY scripts/parse_llm.py $R/out_mistral7_read.jsonl work/lists/MR.json
# builders
[ -s $R/out_qwen14_mem.jsonl ] && $PY scripts/parse_llm.py $R/out_qwen14_mem.jsonl work/builders/Q14.json
[ -s $R/out_qwen14_wide.jsonl ] && $PY scripts/parse_llm.py $R/out_qwen14_wide.jsonl work/builders/Q14W.json
[ -s $R/out_llama8_mem.jsonl ] && $PY scripts/parse_llm.py $R/out_llama8_mem.jsonl work/builders/L8M.json
[ -s work/kge/kge_rotate.json ] && $PY scripts/parse_kge.py work/kge/kge_rotate.json 10 work/builders/KR10.json
[ -s work/kge/kge_rotate.json ] && $PY scripts/parse_kge.py work/kge/kge_rotate.json 25 work/builders/KR25.json
[ -s work/kge/kge_complex.json ] && $PY scripts/parse_kge.py work/kge/kge_complex.json 10 work/builders/KC10.json
ls work/lists work/builders
