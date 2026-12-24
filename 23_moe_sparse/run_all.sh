#!/bin/zsh
# 7 runs, 4 then 3 in parallel (Mac, 1 BLAS thread each). Each run has --deadline 16 minutes.
cd "$(dirname "$0")"
export WANDB_MODE=offline OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { python3 -W ignore train.py --deadline 16 --wandb "$@" > logs/$2.log 2>&1 }
run --name dense --experts 1 &
run --name moe4 --experts 4 &
run --name moe16 --experts 16 &
run --name moe64 --experts 64 &
wait
run --name moe4_nobal --experts 4 --balance 0 &
run --name moe16_nobal --experts 16 --balance 0 &
run --name moe64_nobal --experts 64 --balance 0 &
wait
