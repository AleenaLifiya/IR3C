#!/bin/bash
# IR3C_brats_ablation1 --- train all five interpolation variants to a SHARED epoch budget,
# sequentially, with the TEST SET UNTOUCHED. Then run the curve/plateau analysis, which
# produces the joint continuation decision.
#
#   ./run_abl1_stage1.sh                        # stage 1: 10 epochs, patience not enforced
#   STOP=25 ENFORCE=1 ./run_abl1_stage1.sh      # stage 2: resume all five to the 25-epoch
#                                               # cap with the shared patience rule armed
#
# Stage 2 resumes from each variant's last checkpoint (model + optimiser + scaler + RNG
# state), which is bit-exact: a paused-and-resumed run was verified to produce weights
# identical to an uninterrupted one, and the cosine LR horizon was fixed at 25 epochs from
# the first step, so the schedule is unaffected by the pause.
#
# Sequential on purpose: one training process holds ~44 GB of prepared volumes plus ~12 GB
# on the GPU, so two at once would not fit on this machine.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PY:-python}
STOP=${STOP:-10}
VARIANTS=${VARIANTS:-"linear nearest cubic bilinear bicubic"}
ENFORCE=${ENFORCE:-0}
PFLAG=""; [ "$ENFORCE" = "1" ] && PFLAG="--enforce-patience"
LOG=logs_abl1_stage1.log

echo "[chain] variants ($VARIANTS) to epoch $STOP patience=$ENFORCE  $(date)" | tee -a $LOG
for V in $VARIANTS; do
  if [ -f "runs/IR3C_brats_ablation1/checkpoints/$V/epoch$(printf '%03d' $STOP).pt" ]; then
    echo "[chain] $V already at epoch $STOP -- skipped" | tee -a $LOG
    continue
  fi
  echo "[chain] === $V === $(date)" | tee -a $LOG
  $PY -u run_ir3c_ablation1.py --stages train --variant "$V" --stop-epoch "$STOP" $PFLAG \
      >> "logs_abl1_train_$V.log" 2>&1
  rc=$?
  echo "[chain] $V exit $rc  $(date)" | tee -a $LOG
  if [ $rc -ne 0 ]; then
    echo "[chain] ABORT: $V failed; see logs_abl1_train_$V.log" | tee -a $LOG
    exit $rc
  fi
done

echo "[chain] curve / plateau analysis (no test data)  $(date)" | tee -a $LOG
$PY -u run_ir3c_ablation1.py --stages curves >> $LOG 2>&1
echo "[chain] isolation check  $(date)" | tee -a $LOG
$PY -m ir3c_ablation1.verify_isolation >> $LOG 2>&1
echo "[chain] budget $STOP complete  $(date)" | tee -a $LOG
