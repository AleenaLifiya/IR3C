#!/bin/bash
# IR3C_brats_ablation1 --- EVALUATION phase. Runs only after every training decision is
# frozen (all five variants trained to the shared 25-epoch cap, checkpoints selected on
# VALIDATION only). This is the first stage that reads the test set.
#
#   test_interp   the five RAW initialisations on the frozen 88 x 28 test grid
#   test_models   the five trained models on the same grid
#   aggregate     per-volume CSV, aggregates, paired stats, tables
#   qualitative   missing-slice montages, through-plane views, error maps
#   report        section text + inline macros + markdown twin
#
# Resumable: a stage whose results CSV already exists is skipped.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PY:-python}
LOG=logs_abl1_eval.log

# Single-instance guard. Two concurrent chains would write the same results CSVs and the
# same log, so refuse to start if another instance holds the lock.
LOCK=.abl1_eval.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[eval] REFUSING: another evaluation chain is running (lock $LOCK held by PID \
$(cat $LOCK/pid 2>/dev/null)). Remove $LOCK only if that is stale." | tee -a $LOG
  exit 9
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

echo "[eval] start $(date)" | tee -a $LOG
for S in test_interp test_models aggregate qualitative report; do
  echo "[eval] === $S === $(date)" | tee -a $LOG
  $PY -u run_ir3c_ablation1.py --stages "$S" >> $LOG 2>&1
  rc=$?
  echo "[eval] $S exit $rc  $(date)" | tee -a $LOG
  if [ $rc -ne 0 ]; then
    echo "[eval] ABORT at $S; see $LOG" | tee -a $LOG
    exit $rc
  fi
done
echo "[eval] isolation check $(date)" | tee -a $LOG
$PY -m ir3c_ablation1.verify_isolation >> $LOG 2>&1
echo "[eval] complete $(date)" | tee -a $LOG
