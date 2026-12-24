#!/bin/zsh
# Local run (Mac, loaded): CartPole ablation clip 0.2 / no clip / adaptive KL, 3 seeds each, 100k steps, 3 jobs at a time.
# The wide run (more arms, 5 seeds, Pendulum) is the Kaggle notebook, see tools/kaggle/queue/36_ppo/QUEUE_NOTES.md.
cd "$(dirname "$0")"
PY=${PY:-python3}
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
C="--steps 100000 --deadline 9"
for s in 0 1 2; do
  $PY train.py --seed $s ${=C} --mode clip --wandb --tag cartpole-clip0.2-s$s > logs/cartpole-clip0.2-s$s.log 2>&1 &
  $PY train.py --seed $s ${=C} --mode noclip --wandb --tag cartpole-noclip-s$s > logs/cartpole-noclip-s$s.log 2>&1 &
  $PY train.py --seed $s ${=C} --mode kl --wandb --tag cartpole-kl-s$s > logs/cartpole-kl-s$s.log 2>&1 &
  wait
done
