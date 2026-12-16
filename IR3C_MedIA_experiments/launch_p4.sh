#!/bin/bash
# P4: leave-one-family-out IR3C (Table 11). One model per held-out family U1..U6, trained at the
# matched budget and scored on the P3 test grid, one after another. Resumable: a family with
# .done_<F> is skipped; an interrupted training resumes from its last epoch checkpoint.
OUT=/path/to/IR3C/runs/IR3C_MedIA_P4_lofo
mkdir -p "$OUT/logs"
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
OUT='"$OUT"'
PY=python
L=/path/to/IR3C/IR3C_MedIA_experiments/p4_lofo.py
export IR3C_HPC_OUT="$OUT"
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/STATUS.txt"; }
cd /path/to/IR3C/IR3C_MedIA_experiments
st "P4 chain start"
for F in U1 U2 U3 U4 U5 U6; do
  if [ -f "$OUT/.done_$F" ]; then st "skip $F (done)"; continue; fi
  st "train $F ..."
  $PY $L --family $F --stage train >> "$OUT/logs/train_$F.log" 2>&1 || { st "train $F FAILED (continuing)"; continue; }
  st "train $F OK; eval ..."
  $PY $L --family $F --stage eval >> "$OUT/logs/eval_$F.log" 2>&1 && { touch "$OUT/.done_$F"; st "eval $F OK"; } || st "eval $F FAILED (continuing)"
done
st "P4 chain end"
' > "$OUT/logs/p4_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
