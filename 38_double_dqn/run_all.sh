#!/bin/zsh
# Local: CartPole + Acrobot, DQN vs Double DQN, 3 seeds, 100k steps (the 5-seed grid lives in the Kaggle notebook).
cd "$(dirname "$0")"
PY=${PY:-python3}
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 1 2; do for e in CartPole-v1 Acrobot-v1; do for al in dqn ddqn; do
  $PY train.py --env $e --algo $al --seed $s --steps 100000 --deadline 9 > logs/${(L)e%%-*}-$al-s$s.log 2>&1 &
done; done; done
wait
