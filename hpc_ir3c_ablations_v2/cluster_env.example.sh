#!/usr/bin/env bash
# Copy to cluster_env.sh and edit. slurm/_env.sh sources it automatically.
# Pick ONE of the three.

# --- A. cluster PyTorch module + venv for the extras (recommended) -----------
# module load cuda/12.1 python/3.10
# source "$PKG_ROOT/.venv/bin/activate"
# IR3C_PY="python"

# --- B. conda ----------------------------------------------------------------
# source "$HOME/miniforge3/etc/profile.d/conda.sh"
# conda activate ir3c-ablations
# IR3C_PY="python"

# --- C. Apptainer / Singularity ----------------------------------------------
# IR3C_PY="apptainer exec --nv $PKG_ROOT/ir3c.sif python"

IR3C_PY="${IR3C_PY:-python}"
export IR3C_PY

# Optional: put the data on node-local scratch for faster I/O.
# export IR3C_HPC_DATA=/scratch/$USER/ir3c_data
# export IR3C_HPC_OUT=/scratch/$USER/ir3c_outputs
