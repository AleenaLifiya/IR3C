#!/bin/bash
# Detached (setsid) relaunch of P5; resumes, skipping subjects whose per_slice file exists.
cd /path/to/IR3C
export PYTHONUNBUFFERED=1
setsid nohup python IR3C_MedIA_experiments/p5_realisations.py \
  >> runs/IR3C_MedIA_P5_realisations/logs/run.log 2>&1 < /dev/null &
echo "launched pid $!"
