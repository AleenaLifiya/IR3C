#!/bin/bash
# P3 loss-term arms downstream: run + collect via p3_loss_downstream.py (detached).
RD=/path/to/IR3C/runs/IR3C_MedIA_P3_loss_downstream
mkdir -p "$RD/logs"
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
cd /path/to/IR3C
PY=python
S=IR3C_MedIA_experiments/p3_loss_downstream.py
RD='"$RD"'
$PY $S --stages run >> $RD/logs/run.log 2>&1 && $PY $S --stages collect >> $RD/logs/collect.log 2>&1 \
  && echo "[$(date -u +%FT%TZ)] P3 downstream DONE" >> $RD/STATUS.txt \
  || echo "[$(date -u +%FT%TZ)] P3 downstream FAILED" >> $RD/STATUS.txt
' > "$RD/logs/chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
