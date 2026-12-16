#!/usr/bin/env bash
# Submit the whole pipeline with dependencies, so it runs unattended end to end.
#
#   bash slurm/submit_pipeline.sh              # the 8 required arms
#   INCLUDE_OPTIONAL=1 bash slurm/submit_pipeline.sh   # + the C3 stretch arm
#   MAXC=4 bash slurm/submit_pipeline.sh       # cap concurrent GPU tasks to 4
#
# Stage 2 waits for stage 1 with afterok, so the test split is not touched until every
# arm has finished training. Stage 3 waits for stage 2.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.."
MAXC="${MAXC:-8}"
NARM=8
if [ "${INCLUDE_OPTIONAL:-0}" = "1" ]; then NARM=9; fi

echo "== 0/3 verify =="
V=$(sbatch --parsable slurm/00_verify.sbatch)
echo "   job $V"

echo "== 1/3 train $NARM arms (array, max $MAXC concurrent) =="
T=$(sbatch --parsable --dependency=afterok:$V \
      --array=0-$((NARM-1))%$MAXC slurm/01_train_array.sbatch)
echo "   job $T"

echo "== 2/3 evaluate (waits for ALL arms; first read of the test split) =="
E=$(sbatch --parsable --dependency=afterok:$T slurm/02_evaluate_array.sbatch)
echo "   job $E"

echo "== 3/3 aggregate + pack results =="
A=$(sbatch --parsable --dependency=afterok:$E slurm/03_aggregate.sbatch)
echo "   job $A"

echo
echo "Submitted. Watch with:  squeue -u \$USER"
echo "When job $A finishes, send back:  results/ir3c_ablation_results_*.tar.gz"
