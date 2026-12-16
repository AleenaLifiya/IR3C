#!/bin/bash
# P3: A3_direct fine-tunes for Table 2 "direct" rows -- IXI-tiny (~0.5 h), then OAIZIB (~27 h).
# IXI init/setup/verify_frozen were run by hand on 2026-11-18 (first preflight); the chain
# re-runs its preflight with the expected-failure set, then fine-tunes.
OUT=/path/to/IR3C/runs/IR3C_MedIA_P3_ablations
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
cd /path/to/IR3C
OUT='"$OUT"'
PY=python
L=IR3C_MedIA_experiments/p3_a3_finetune.py
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/A3FT_STATUS.txt"; }
st "A3 fine-tune chain start"
$PY $L --dataset ixi --stages preflight,finetune,test,compare >> $OUT/logs/a3ft_ixi.log 2>&1 \
  && st "IXI OK" || st "IXI FAILED"
$PY $L --dataset oaizib --stages init,audit,setup,verify_frozen,preflight,finetune,test,compare \
  >> $OUT/logs/a3ft_oaizib.log 2>&1 && st "OAIZIB OK" || st "OAIZIB FAILED"
st "A3 fine-tune chain end"
' > "$OUT/logs/a3ft_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
