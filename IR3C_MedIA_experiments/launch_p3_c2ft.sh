#!/bin/bash
# P3 follow-up: C2_no_positional (no geometry profiles) fine-tunes on IXI-tiny (~0.5 h) and
# OAIZIB (~27 h), to check the BraTS "profiles not needed" result on the other datasets.
# Queued behind the A3 fine-tune chain (waits for "A3 fine-tune chain end").
# IXI init/setup/verify_frozen/preflight were run by hand on 2026-11-19 (passed).
OUT=/path/to/IR3C/runs/IR3C_MedIA_P3_ablations
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
cd /path/to/IR3C
OUT='"$OUT"'
PY=python
L=IR3C_MedIA_experiments/p3_c2_finetune.py
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/C2FT_STATUS.txt"; }
st "C2 fine-tune chain queued (waiting for A3 chain end)"
until grep -q "A3 fine-tune chain end" "$OUT/A3FT_STATUS.txt" 2>/dev/null; do sleep 300; done
st "C2 fine-tune chain start"
$PY $L --dataset ixi --stages finetune,test,compare >> $OUT/logs/c2ft_ixi.log 2>&1 \
  && st "IXI OK" || st "IXI FAILED"
$PY $L --dataset oaizib --stages init,audit,setup,verify_frozen,preflight,finetune,test,compare \
  >> $OUT/logs/c2ft_oaizib.log 2>&1 && st "OAIZIB OK" || st "OAIZIB FAILED"
st "C2 fine-tune chain end"
' > "$OUT/logs/c2ft_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
