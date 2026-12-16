#!/bin/bash
# P3: formulation + loss-term ablation, trained locally from the HPC package code through
# IR3C_MedIA_experiments/p3_train_arm.py (runtime patches only; the package folder is not
# edited; outputs are redirected with IR3C_HPC_OUT).
#
# Budget = matched: every arm runs epochs 1..10 of the package's 25-epoch cosine schedule
# (--stop-epoch 10 -> step 12,510), i.e. exactly the trajectory from which IR3_matched was
# selected. A0 seed 42 = runs/IR3C_brats_ablation1/checkpoints/linear (same harness, shared
# seed-42 init), not retrained.
#
# Phase 1: smoke one arm per distinct code path (2 train volumes, 1 epoch) into smoke/.
# Phase 2: real runs, one after another; each arm resumes from its last epoch checkpoint.
OUT=/path/to/IR3C/runs/IR3C_MedIA_P3_ablations
mkdir -p "$OUT/logs"
export PYTHONUNBUFFERED=1
setsid nohup bash -c '
OUT='"$OUT"'
PY=python
W=/path/to/IR3C/IR3C_MedIA_experiments/p3_train_arm.py
SMOKE="B3_no_gradient A1_unbounded A3_direct C2_no_positional C3_single_R A0_ir3c_s43 A3_direct_s43"
ARMS="B1_no_background B2_no_structure B3_no_gradient A1_unbounded A2_nonzero_init A3_direct C1_uniform_only C2_no_positional C3_single_R C4_binary_mask A0_ir3c_s43 A0_ir3c_s44 A3_direct_s43 A3_direct_s44 C2_no_positional_s43 C2_no_positional_s44"
st() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/CHAIN_STATUS.txt"; }
cd /path/to/IR3C/IR3C_MedIA_experiments
st "P3 chain start (launch_p3.sh via p3_train_arm.py), stop-epoch 10, 16 arms"
if [ ! -f "$OUT/smoke/.ok" ]; then
  for a in $SMOKE; do
    IR3C_HPC_OUT="$OUT/smoke" $PY $W --arm $a --limit-train 2 --stop-epoch 1 \
      > "$OUT/logs/smoke_$a.log" 2>&1 || { st "SMOKE FAILED $a"; exit 1; }
    st "smoke OK $a"
  done
  touch "$OUT/smoke/.ok"
fi
for a in $ARMS; do
  if [ -f "$OUT/.done_$a" ]; then st "skip $a (done)"; continue; fi
  st "train $a ..."
  IR3C_HPC_OUT="$OUT" $PY $W --arm $a --stop-epoch 10 \
    >> "$OUT/logs/train_$a.log" 2>&1 && { touch "$OUT/.done_$a"; st "train $a OK"; } \
    || st "train $a FAILED (continuing)"
done
st "P3 training chain end"
' > "$OUT/logs/p3_chain.log" 2>&1 < /dev/null &
echo "launched pid $!"
