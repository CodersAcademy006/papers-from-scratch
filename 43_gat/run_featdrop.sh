#!/bin/sh
# Citeseer, seeds 100-109, with and without the authors' feature dropout; 4 single-thread processes. Issue #117.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=offline
for r in "100 3" "103 3" "106 2" "108 2"; do
  set -- $r
  nice python3 run_experiments.py --tag fd --cfgs citeseer_featdrop,citeseer_gat --seed0 $1 --seeds $2 --deadline-min 60 --run-timeout 600 --no-figures > logs/fd_run_s$1.log 2>&1 &
done
wait
