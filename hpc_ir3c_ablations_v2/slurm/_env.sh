#!/usr/bin/env bash
# Shared environment for every sbatch script. Edit THIS file for your cluster.
set -u
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export IR3C_HPC_ROOT="$PKG_ROOT"

# --- EDIT ME: how your cluster provides Python + CUDA ------------------------
# Option A (recommended): a cluster PyTorch module + a venv holding only the extras.
#   module load cuda/12.1 python/3.10
#   source "$PKG_ROOT/.venv/bin/activate"
# Option B: conda
#   source ~/miniforge3/etc/profile.d/conda.sh && conda activate ir3c-ablations
# Option C: Apptainer -- then PY below is unused; see slurm/README_SLURM.md
[ -f "$PKG_ROOT/cluster_env.sh" ] && source "$PKG_ROOT/cluster_env.sh"

PY="${IR3C_PY:-python}"
export PYTHONUNBUFFERED=1
# Keep BLAS from oversubscribing the cores Slurm actually granted.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p "$PKG_ROOT/logs" "$PKG_ROOT/outputs"
