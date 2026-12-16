#!/usr/bin/env bash
# IR3C stages that run once I3Net training finishes.
#
# The wait predicate is a PID FILE, not a pgrep pattern. An earlier version matched on the
# command line, which is fragile: the pattern can fail to match (firing the chain early) or
# match the wrong thing. Waiting on `kill -0 <pid>` is unambiguous.
#
# Nothing heavy is run concurrently with training. The training process holds ~72 GB of
# preprocessed volumes; running another model-loading stage beside it previously exhausted
# system memory and cost a partially-trained model.
#
# The ArSSR LR-schedule sensitivity run is included because ArSSR's OWN training curve
# showed its loss flat from step ~3500 while its learning rate had already decayed to
# 1.25e-5, continuing to 4.9e-8 -- the shape-faithful mapping of upstream's 12 halvings onto
# a 10x shorter budget froze the model for ~72 % of its budget. The diagnosis used ArSSR's
# training log alone; no test score was consulted. ir3_comparisons.md §4 asks that no model
# underperform merely because it was stopped too early, and §21 that unexpected performance
# be investigated rather than reported at face value.
set -u
cd /path/to/IR3C
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate xdiff
RUN=runs/brats_ir3c_20260902
PIDFILE=.ir3c_train_pid

if [[ -f "$PIDFILE" ]]; then
  TP=$(cat "$PIDFILE")
  echo "[chain] waiting for training pid $TP ..."
  while kill -0 "$TP" 2>/dev/null; do sleep 60; done
  echo "[chain] training pid $TP exited at $(date)"
else
  echo "[chain] no $PIDFILE; refusing to guess whether training is running" >&2
  exit 1
fi

run_stage () {
  echo "[chain] === $1 === $(date)"
  python -u run_ir3c.py --stages "$1" --run-dir "$RUN" \
      && echo "[chain] $1 OK" || echo "[chain] $1 FAILED (rc=$?)"
}

run_stage preflight          # regenerated with the two ArSSR alignment gates
run_stage test_i3net
run_stage report             # refresh with I3Net included, before the long tail
run_stage train_arssr_sens   # LR-schedule sensitivity run (~4 h)
run_stage test_arssr_sens
run_stage diagnostics
run_stage qualitative
run_stage report             # final regeneration, all methods
echo "[chain] ALL DONE $(date)"
