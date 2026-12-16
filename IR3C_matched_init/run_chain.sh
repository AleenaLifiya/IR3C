#!/usr/bin/env bash
# IXI-tiny (short) then OAIZIB (~21 h fine-tune + ~5 h test), then the isolation check.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=python
L=IR3C_matched_init/launch_matched_init.py
LOG=IR3C_matched_init/logs
STATUS=IR3C_matched_init/CHAIN_STATUS.txt
mkdir -p "$LOG"
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATUS"; }

st "chain start (pid $$)"
st "IXI matched-init ..."
if $PY $L --dataset ixi \
     --stages init,setup,verify_frozen,preflight,finetune,test,report,compare \
     > "$LOG/ixi.log" 2>&1; then st "IXI OK"; else st "IXI FAILED (see $LOG/ixi.log)"; fi

st "OAIZIB matched-init ..."
if $PY $L --dataset oaizib \
     --stages init,audit,setup,verify_frozen,preflight,finetune,test,report,compare \
     > "$LOG/oaizib.log" 2>&1; then st "OAIZIB OK"; else st "OAIZIB FAILED (see $LOG/oaizib.log)"; fi

if $PY IR3C_matched_init/isolation_snapshot.py after > "$LOG/isolation.log" 2>&1; then
  st "isolation OK: no pre-existing file changed"
else
  st "ISOLATION CHECK FAILED (see $LOG/isolation.log)"
fi
st "chain end"
