#!/bin/bash
# IR3C_more_comparisons phase 2: DCSRN retrained on the protocol's own mask distribution
# and evaluated on all seven families. Resumable, same as run_pipeline.sh.
set -u
PY=${PY:-python}
cd /path/to/IR3C
L=IR3C_more_comparisons/logs
for S in train_dcsrn_mixed test_dcsrn_mixed; do
  echo "================ $S  $(date -Is) ================"
  $PY run_ir3c_more.py --stages "$S" > "$L/stage_$S.log" 2>&1
  rc=$?
  echo "$S exit=$rc  $(date -Is)"
  if [ $rc -ne 0 ]; then echo "STAGE $S FAILED (rc=$rc); see $L/stage_$S.log" >&2; exit $rc; fi
done
echo "MIXED PIPELINE COMPLETE $(date -Is)"
