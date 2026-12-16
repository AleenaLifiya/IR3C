#!/bin/bash
# ============================================================================
# IR3C_experiments_V2 -- the ordered, RESUMABLE execution chain.
#
#   ./run_v2_chain.sh                 # run every remaining phase in order
#   PHASES="stage2_ixi" ./run_v2_chain.sh
#   ./run_v2_chain.sh --list
#
# Every phase is idempotent: a phase whose output already exists skips itself, and every
# training call resumes from its latest V2 checkpoint. Training is strictly SEQUENTIAL --
# one process holds tens of GB of prepared volumes plus the GPU, and this machine has one
# GB10 with unified memory, so two at once will not fit.
#
# A single-instance lock prevents two chains writing the same result CSVs; that mistake
# corrupted ablation 1's results once and had to be recomputed.
# ============================================================================
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
V2=$(pwd)
PY=${PY:-python}
LOGDIR="$V2/logs"
mkdir -p "$LOGDIR"
CHAINLOG="$LOGDIR/v2_chain.log"

ALL_PHASES_PREVIEW="stage1 stage2_ixi stage2_oaizib stage3 stage4 stage5 stage6 deliverables"
if [ "${1:-}" = "--list" ]; then echo "$ALL_PHASES_PREVIEW"; exit 0; fi

LOCK="$V2/.v2_chain.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[chain] REFUSING: another chain is running (lock $LOCK held by PID \
$(cat "$LOCK/pid" 2>/dev/null)). Remove $LOCK only if that is stale." | tee -a "$CHAINLOG"
  exit 9
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

say() { echo "[chain $(date '+%F %T')] $*" | tee -a "$CHAINLOG"; }

run() {   # run <logfile> <command...>
  local lf="$1"; shift
  say "RUN $* -> logs/$(basename "$lf")"
  "$@" >> "$lf" 2>&1
  local rc=$?
  say "EXIT $rc  $*"
  return $rc
}

ALL_PHASES="stage1 stage2_ixi stage2_oaizib stage3 stage4 stage5 stage6 deliverables"
PHASES=${PHASES:-$ALL_PHASES}
if [ "${1:-}" = "--list" ]; then echo "$ALL_PHASES"; exit 0; fi

S2="$V2/stage2_finetune/run_stage2.py"
S4="$V2/stage4_ablationA/run_ablation_a.py"

# ---------------------------------------------------------------- stage 1
phase_stage1() {
  if [ -f "$V2/stage1_profiling/tables/table_complexity_per_unit.csv" ]; then
    say "stage1 already complete -- skipped"; return 0
  fi
  run "$LOGDIR/stage1_profiling.log" $PY -u "$V2/stage1_profiling/profile_models.py" \
      --stage units,volumes,classical,tables --reps 30 --warmup 5 --n-volumes 5 \
      --volume-reps 3
}

# ---------------------------------------------------------------- stage 2
stage2_dataset() {
  local DS="$1"
  local L="$LOGDIR/stage2_${DS}.log"
  run "$L" $PY -u "$S2" --dataset "$DS" --stages setup,preflight || return $?
  if [ ! -f "$V2/stage2_finetune/$DS/smoke/smoke_results.csv" ]; then
    run "$L" $PY -u "$S2" --dataset "$DS" --stages smoke || return $?
  fi
  # training: sequential, per model, resumable
  # DCSRNmix (the mixed-mask DCSRN variant reported on BraTS) trains AFTER the dcsrn_mode
  # probe, because it reuses that probe's per-R inference mode instead of re-probing.
  for M in DCSRN I3Net SAINT DCSRNmix ArSSR; do
    run "$LOGDIR/stage2_${DS}_${M}.log" $PY -u "$S2" --dataset "$DS" --model "$M" \
        --stages train || return $?
    if [ "$M" = "DCSRN" ]; then
      run "$LOGDIR/stage2_${DS}_dcsrnmode.log" $PY -u "$S2" --dataset "$DS" \
          --stages dcsrn_mode || return $?
    fi
  done
  run "$L" $PY -u "$S2" --dataset "$DS" --stages selection_audit || return $?
  run "$L" $PY -u "$S2" --dataset "$DS" --stages test || return $?
  run "$L" $PY -u "$S2" --dataset "$DS" --stages aggregate,qualitative || return $?
  run "$LOGDIR/isolation.log" $PY -u -m ir3c_v2.verify_isolation --allow-stage6
}

phase_stage2_ixi()    { stage2_dataset IXI; }
phase_stage2_oaizib() { stage2_dataset OAIZIB; }

# ---------------------------------------------------------------- stage 3
phase_stage3() {
  run "$LOGDIR/stage3_nmse.log" $PY -u "$V2/stage3_nmse/test_nmse.py" || return $?
  run "$LOGDIR/stage3_nmse.log" $PY -u "$V2/stage3_nmse/build_nmse_tables.py"
}

# ---------------------------------------------------------------- stage 4
phase_stage4() {
  local L="$LOGDIR/stage4_ablationA.log"
  local RDIR="$V2/stage4_ablationA/runs/IR3C_brats_ablation_v2/A_anchor"
  run "$L" $PY -u "$S4" --stages setup,preflight || return $?
  if [ ! -f "$RDIR/provenance/sanity_tests.csv" ]; then
    run "$L" $PY -u "$S4" --stages sanity || return $?
  fi
  # stage 1: every trained arm to 10 epochs, patience NOT enforced, test set untouched
  for ARM in A1_unbounded A2_nonzero_init A3_direct; do
    if [ -f "$RDIR/checkpoints/$ARM/epoch010.pt" ]; then
      say "stage4 $ARM already at epoch 10 -- skipped"; continue
    fi
    run "$LOGDIR/stage4_train_$ARM.log" $PY -u "$S4" --stages train --arm "$ARM" \
        --stop-epoch 10 || return $?
  done
  run "$L" $PY -u "$S4" --stages curves || return $?
  # stage 2: joint continuation to the 25-epoch cap with patience armed
  for ARM in A1_unbounded A2_nonzero_init A3_direct; do
    if [ -f "$RDIR/checkpoints/$ARM/epoch025.pt" ]; then
      say "stage4 $ARM already at epoch 25 -- skipped"; continue
    fi
    run "$LOGDIR/stage4_train_$ARM.log" $PY -u "$S4" --stages train --arm "$ARM" \
        --stop-epoch 25 --enforce-patience || return $?
  done
  run "$L" $PY -u "$S4" --stages curves,select || return $?
  run "$L" $PY -u "$S4" --stages test_models || return $?
  run "$L" $PY -u "$S4" --stages aggregate,qualitative,report || return $?
  run "$LOGDIR/isolation.log" $PY -u -m ir3c_v2.verify_isolation --allow-stage6
}

# ---------------------------------------------------------------- stage 5/6
phase_stage5() {
  run "$LOGDIR/stage5_validation.log" $PY -u "$V2/stage5_validation/validate_all.py"
}

# The terminal deliverable. Rendered from the state on disk, so it materialises on its own
# when the series finishes with no operator present. Run last, after the PDFs are rebuilt,
# so it can report their page counts and QA verdicts.
phase_deliverables() {
  run "$LOGDIR/deliverables.log" $PY -u "$V2/stage5_validation/build_deliverables.py"
}

phase_stage6() {
  # --no-regen is REQUIRED here, not a convenience. The complete report's compile.sh
  # re-runs run_ir3c_ablation1.py and run_ir3c_more.py --stages aggregate,report, which
  # WRITE INTO runs/IR3C_brats_ablation1/ and IR3C_more_comparisons/ -- trees this series
  # holds read-only, and the first is the input Ablation A's reused control depends on. It
  # also runs five CUDA figure generators. --no-regen compiles main.tex directly: the V2
  # sections carry numbers generated from V2 CSVs, and the pre-existing tables and figures
  # are used exactly as the last full build produced them. --verify-idempotent proves the
  # main.tex patcher is a no-op on a second run (ablation1's patcher once appended twice).
  run "$LOGDIR/stage6_reports.log" $PY -u "$V2/stage6_reports/update_reports.py" \
      --no-regen --verify-idempotent
}

# ---------------------------------------------------------------- driver
say "=== IR3C_experiments_V2 chain starting; phases: $PHASES ==="
$PY -u -m ir3c_v2.verify_isolation --snapshot >> "$LOGDIR/isolation.log" 2>&1
for P_ in $PHASES; do
  say ">>> phase $P_"
  if ! "phase_$P_"; then
    say "!!! phase $P_ FAILED -- chain stops here. Fix, then re-run: the chain is resumable."
    exit 1
  fi
  say "<<< phase $P_ complete"
  $PY -u -m ir3c_v2.masterlog >> "$LOGDIR/isolation.log" 2>&1
done
say "=== chain complete: $PHASES ==="
