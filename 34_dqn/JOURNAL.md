# 34 - Playing Atari with Deep Reinforcement Learning (DQN)

Mnih et al. 2013, arXiv:1312.5602. Issue #29. Numpy only for the learner; Gymnasium + ale-py only as the simulator.

## Deviations first

1. **Atari Pong is not trained to a result.** gymnasium[atari] + ale-py install fine and ALE/Pong-v5 runs, and the full paper pipeline is implemented (gray, 210x160 -> 110x84 bilinear, 84x84 crop, frame skip 4, 4-frame stack, reward sign clipping, paper CNN 16x8x8/4 -> 32x4x4/2 -> FC256 -> actions, hand backward, gradchecked). Measured throughput on this Mac while shared with other jobs (load 14-27): 5-16 agent steps/s (16 when quiet, 5 when starved), so a 20 min run is at most ~15k agent steps (60k frames); the paper used 10M frames. The Pong run (`logs/pong-replay-s0.json`, stopped by me at 4000 agent steps = 16k frames after the machine starved it) only shows the pipeline running end to end: episode return -21 then -20, avg max Q 0.99 then 0.55. Not a result. No learning claim for Atari.
2. **Learning curves, ablation and evaluation use CartPole-v1** with an MLP Q-network (4-64-64-2), same algorithm: replay memory, linear epsilon anneal, RMSProp, y = r + gamma max Q(s', a'), no target network (paper-faithful).
3. Replay capacity 50k (paper 1M), anneal over 20k steps (paper 1M frames), batch 32, gamma 0.99, RMSProp lr 1e-3 rho 0.95 eps 1e-2, learning starts after 1000 steps. Loss is 0.5 * mean squared TD error, no error clipping.
4. No max over the last two frames (that is the 2015 paper). Pong crop rows 18:102 of the 110-row image, game specific.
5. An extra arm, replay + target network copied every 1000 steps (the 2015 fix), is run only as a clearly labelled reference, not as part of the paper.
6. Held-out states for the "average max Q" curve (Fig. 2 right) are 500 states from a random policy collected before training (paper: a fixed set from random play too). Epoch = 2000 steps, not 50k. Greedy evaluation uses eps=0.05 as in the paper.

## Entry 1 - paper notes

Algorithm 1: initialise replay D, Q random. Each step: with prob eps pick random a, else argmax Q(phi(s), a); step the emulator, store (phi_t, a_t, r_t, phi_{t+1}); sample a minibatch from D; y_j = r_j if terminal else r_j + gamma max_a' Q(phi_{j+1}, a'); gradient step on (y_j - Q(phi_j, a_j))^2 (Eq. 3, the target is a constant, no gradient through it). Reward is clipped to its sign, frame skip k=4 (k=3 for Space Invaders), RMSProp, minibatch 32, eps annealed 1 -> 0.1 over the first 1M frames, replay of the most recent 1M frames. Network: input 84x84x4, conv 16 8x8 stride 4 + ReLU, conv 32 4x4 stride 2 + ReLU, FC 256 + ReLU, linear output with one unit per action (so one forward pass gives all Q values). Fig. 2 plots average reward per episode and average max Q on a held-out set of states; the Q curve is smoother than the reward curve.

Easy-to-miss points: terminal transitions use y = r only; the time-limit truncation of CartPole at 500 steps is NOT terminal (it bootstraps), done flag in the buffer is `terminated`, not `truncated`. The target is computed with the same network being trained (no target net in this paper).

## Entry 2 - implementation and gradcheck

`nn.py`: Conv via im2col with `sliding_window_view` (backward scatters with a k*k loop), Dense, ReLU, Flatten, RMSProp, `td_loss` returning loss and writing grads only into the taken action's output. `dqn.py`: replay buffer, Atari preprocessing and CartPole wrapper. `train.py`: agent loop, offline wandb (project papers-from-scratch, group 34_dqn).

Gradcheck (`test_gradcheck.py`, float64, central difference eps 1e-6, rel error = |a-n|/max(|a|,|n|,1e-8), pass if median < 1e-6 per tensor): the MLP, the full paper CNN on 4x84x84 inputs, and the CNN with a real TD target y = r + 0.99 max Q(s'). All tensors pass, medians 1e-11 to 1e-8 (`logs/gradcheck.json`, `figures/gradcheck_summary.png`). A median of exactly 0 means both gradients were exactly 0 at the sampled coordinates (dead ReLU units), that is a pass under the abs floor but weak evidence for those tensors; the other tensors carry the check.

## Entry 3 - runs, ablation, evaluation (2026-12-24)

Setup: CartPole-v1, MLP 4-64-64-2, 100k env steps, 3 seeds per arm, `run_all.sh` (all logs in `logs/`, curves in `figures/`, wandb group 34_dqn, offline then synced). Arms: replay (paper), no replay (train on the single newest transition each step, i.e. online Q-learning), replay + target net (extra reference, not in this paper). Final evaluation: 100 episodes, eps = 0.05, taken from the end-of-training weights (`logs/*-weights.npz`).

| arm | seed | 100-episode eval mean | min | max avg-max-Q seen |
|---|---|---|---|---|
| replay (paper) | 0 | 500 | 500 | 39583 |
| replay (paper) | 1 | 476 | 198 | 6785 |
| replay (paper) | 2 | 152 | 22 | 8840 |
| no replay | 0 | 151 | 134 | 3128 |
| no replay | 1 | 231 | 207 | 3841 |
| no replay | 2 | 11 | 8 | 7975 |
| replay + target net (extra) | 0 | 175 | 146 | 65 |
| replay + target net (extra) | 1 | 286 | 12 | 78 |
| replay + target net (extra) | 2 | 345 | 313 | 73 |

(500 is the CartPole cap. Table also in `logs/results_table.md`; plots `figures/fig2_style.png`, `cartpole_return.png`, `cartpole_eval.png`, `cartpole_avg_max_q.png`, `cartpole_loss.png`.)

What the numbers say, without over-reading three seeds:
- **Replay helps.** Training return averaged over the last 10 epochs: replay 272, no replay 79. Without replay the learning curve stays near 50-100 and one seed ended at 11 (a collapsed policy). Consecutive transitions are strongly correlated, which is the paper's argument for the buffer. The ablation separates the arms clearly, even though replay itself is far from stable.
- **Paper-faithful DQN is unstable here.** Replay seed 0 hits 500 on all 100 eval episodes, seed 1 averages 476, seed 2 ends at 152, and every replay seed's training return crashed and recovered several times. Average max Q is not a calibrated value: true return is at most ~100 (gamma 0.99), but avg max Q reaches 4e4 on seed 0. There is no terminal penalty and CartPole truncation at 500 bootstraps, and with no target net the bootstrapped target moves with every update, so Q chases itself upward. In the paper the Q curve is smooth; ours is not, and I do not claim the Fig. 2 smoothness.
- **The 2015 target network fixes the Q scale** (avg max Q 65-78, close to the ~100 ceiling and smooth) but did not give higher returns in 100k steps (last-10-epoch train mean 233, eval 175/286/345). Extra reference only.
- Not tested: more seeds, hyperparameter sweep, Huber loss, longer runs. With 3 seeds the replay vs target-net ordering is not established; only replay vs no replay is clear.

Bugs and lessons while building:
- `RMSProp.__init__` and the target-copy read `grads` before the first backward and crashed; fixed by zero-initialising the grad buffers.
- First launches of 9 runs with default BLAS threads were very slow on the shared Mac (load 14+); setting OMP/VECLIB/OPENBLAS threads to 1 fixed per-run throughput. The 100k-step runs still took long in wall time because other jobs shared the machine.
- Pong at 5-16 agent steps/s is the reason Atari is only a pipeline demo (deviation 1).
