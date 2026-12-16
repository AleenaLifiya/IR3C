#!/bin/bash
# P3 evaluation: score every trained ablation arm on the BraTS-GLI test grid
# (88 subj x U0..U6 x R 2/4/8/16 + R4 30% burst rejection) with p3_evaluate.py, one process
# per arm (C2/C4 zeroing is a process-wide patch). Smokes (1 subject, all code paths) were run
# by hand into eval_smoke/. Resumable: finished arms have eval/results_<tag>.csv, unfinished
# arms resume per subject.
OUT=/path/to/IR3C/runs/IR3C_MedIA_P3_ablations
mkdir -p "$OUT/logs"
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
OUT='"$OUT"'
PY=python
E=/path/to/IR3C/IR3C_MedIA_experiments/p3_evaluate.py
TAGS="A0_ir3c A0_ir3c_s43 A0_ir3c_s44 B1_no_background B2_no_structure B3_no_gradient A1_unbounded A2_nonzero_init A3_direct A3_direct_s43 A3_direct_s44 C1_uniform_only C1_uniform_only@best C2_no_positional C2_no_positional_s43 C2_no_positional_s44 C3_single_R C4_binary_mask"
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/EVAL_STATUS.txt"; }
st "P3 eval chain start (launch_p3_eval.sh), 18 tags"
for t in $TAGS; do
  if [ -f "$OUT/eval/results_$t.csv" ]; then st "skip $t (done)"; continue; fi
  st "eval $t ..."
  $PY $E --arm $t >> "$OUT/logs/eval_$t.log" 2>&1 && st "eval $t OK" || st "eval $t FAILED (continuing)"
done
st "P3 eval chain end"
' > "$OUT/logs/p3_eval_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
