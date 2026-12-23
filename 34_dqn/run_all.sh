#!/bin/zsh
# CartPole: paper-faithful replay vs no-replay ablation, 3 seeds each, all in parallel, then replay + target net (2015 trick,
# extra reference) 2 seeds. Pong (paper CNN) with RUN_PONG=1, hard deadline, will not learn in this budget (see JOURNAL).
# Single-threaded BLAS: on a loaded Mac the default thread pool made these small matmuls ~10x slower.
# 40k steps / eps anneal 8k: the Mac was shared with other jobs (load ~14), 100k steps per run did not fit the time limit.
cd "$(dirname "$0")"
PY=${PY:-python3}
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
C="--steps 40000 --eps-steps 8000 --deadline 28"
[ -n "$RUN_PONG" ] && $PY train.py --env ALE/Pong-v5 --steps 100000 --eps-steps 10000 --learn-start 1000 --replay 8000 --lr 2.5e-4 --epoch 2000 --eval-eps 1 --heldout 300 --deadline 20 --tag pong-replay-s0 > logs/pong-replay-s0.log 2>&1 &
for s in 0 1 2; do
  $PY train.py --seed $s $C --tag cartpole-replay-s$s > logs/cartpole-replay-s$s.log 2>&1 &
  $PY train.py --seed $s $C --no-replay --tag cartpole-noreplay-s$s > logs/cartpole-noreplay-s$s.log 2>&1 &
done
wait
for s in 0 1; do
  $PY train.py --seed $s $C --target-every 1000 --tag cartpole-target-s$s > logs/cartpole-target-s$s.log 2>&1 &
done
wait
