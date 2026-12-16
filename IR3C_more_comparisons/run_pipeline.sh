#!/bin/bash
# IR3C_more_comparisons: the full training + testing pipeline, in order.
# Every stage is resumable: a stage whose selected_*.json / results_*.csv already exists
# skips itself, so the script can be re-run after an interruption.
set -u
PY=${PY:-python}
cd /path/to/IR3C
L=IR3C_more_comparisons/logs
for S in lrprobe train_saint cache_saint train_saint_rfn train_dcsrn \
         test_saint test_dcsrn latency; do
  echo "================ $S  $(date -Is) ================"
  $PY run_ir3c_more.py --stages "$S" > "$L/stage_$S.log" 2>&1
  rc=$?
  echo "$S exit=$rc  $(date -Is)"
  if [ $rc -ne 0 ]; then echo "STAGE $S FAILED (rc=$rc); see $L/stage_$S.log" >&2; exit $rc; fi
done
echo "PIPELINE COMPLETE $(date -Is)"
