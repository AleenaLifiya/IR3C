#!/bin/bash
# P1: OAIZIB arm of IR3C_SliceReject_all (stage1 -> stage2 -> stage3), same commands as
# IR3C_SliceReject_all/run_all.sh but OAIZIB only. Detached; stage1 resumes per subject.
cd /path/to/IR3C/IR3C_SliceReject_all
export PYTHONUNBUFFERED=1
OUT=../runs/IR3C_SliceReject_all
setsid nohup bash -c '
PY=python
OUT=../runs/IR3C_SliceReject_all
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/CHAIN_STATUS.txt"; }
set -o pipefail
st "OAIZIB-only chain start (P1, IR3C_MedIA_experiments/launch_p1.sh)"
st "OAIZIB stage1 ..."
$PY stage1_recon.py --dataset OAIZIB >> "$OUT/logs/stage1_OAIZIB.log" 2>&1 || { st "OAIZIB stage1 FAILED"; exit 1; }
st "OAIZIB stage1 OK"
$PY stage2_stats.py --dataset OAIZIB > "$OUT/logs/stage2_OAIZIB.log" 2>&1 || { st "OAIZIB stage2 FAILED"; exit 1; }
st "OAIZIB stage2 OK"
$PY stage3_figures.py --dataset OAIZIB > "$OUT/logs/stage3_OAIZIB.log" 2>&1 || st "OAIZIB stage3 FAILED (see log)"
$PY stage3_figures.py --cross > "$OUT/logs/stage3_cross_P1.log" 2>&1 || st "cross figures FAILED"
st "OAIZIB-only chain end"
' > "$OUT/logs/p1_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
