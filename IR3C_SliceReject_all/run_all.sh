#!/usr/bin/env bash
# IR3C_SliceReject_all — full chain, resumable (stage 1 skips finished subjects).
#   nohup bash IR3C_SliceReject_all/run_all.sh > runs/IR3C_SliceReject_all/chain.log 2>&1 &
# Status: runs/IR3C_SliceReject_all/CHAIN_STATUS.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=python
OUT=../runs/IR3C_SliceReject_all
mkdir -p "$OUT/logs"
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/CHAIN_STATUS.txt"; }

st "chain start"
if [ ! -f "$OUT/OAIZIB/smoke/metrics.csv" ]; then
  st "OAIZIB smoke (leakage + p=0 gate) ..."
  $PY stage1_recon.py --dataset OAIZIB --smoke > "$OUT/logs/stage1_OAIZIB_smoke.log" 2>&1
  st "OAIZIB smoke OK"
fi
for DS in IXI BraTS OAIZIB; do
  st "$DS stage1 ..."
  $PY stage1_recon.py --dataset $DS > "$OUT/logs/stage1_$DS.log" 2>&1
  st "$DS stage1 OK"
  $PY stage2_stats.py --dataset $DS > "$OUT/logs/stage2_$DS.log" 2>&1
  st "$DS stage2 OK"
  $PY stage3_figures.py --dataset $DS > "$OUT/logs/stage3_$DS.log" 2>&1 || st "$DS stage3 FAILED (see log)"
done
$PY stage3_figures.py --cross > "$OUT/logs/stage3_cross.log" 2>&1 || st "cross figures FAILED"
st "chain end"
