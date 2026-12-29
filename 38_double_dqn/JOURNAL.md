# 38 - Deep Reinforcement Learning with Double Q-learning (Double DQN)

van Hasselt, Guez, Silver 2015, arXiv:1509.06461. Issue #33. Numpy only for the learner (MLP + hand backward from 34_dqn); Gymnasium only as the simulator.

## Deviations first

1. **No Atari.** Same call as 34_dqn: CartPole-v1 and Acrobot-v1 with a 4/6-64-64-actions MLP. The paper's Atari scores (Table, 49 games) are not reproduced and no claim is made about them.
2. **The paper's synthetic overestimation demo (Fig 1 bound, Fig 2 function-fit with 10 actions) is skipped.** It is a synthetic construction, not data or an environment. What is reproduced is the spirit of Fig 3: value estimate vs the true discounted return of the policy, measured on real environments.
3. **Target network period 500 steps** (paper: 10k frames), replay 50k, eps 1 -> 0.05 over 20k steps, RMSProp lr 1e-3 (paper used the DQN 2015 settings), batch 32, gamma 0.99. DQN and Double DQN share every hyperparameter and seed; only the target differs.
4. **Truth is measured from simulator-restored states**, not from the end of an episode as in the paper (paper: discounted return from visited states of the best learned policy). Probe: 24 states spread over greedy episodes of the current policy, restore the simulator state, roll the greedy policy 500 steps, sum gamma^t r. Envs are deterministic after reset, so one rollout is exact. Horizon residual gamma^500 = 0.0066 of the value (about 0.7 on CartPole at Q ~ 100). Time-limit truncation is ignored in the rollout (bootstrapped in training) so both sides estimate the same infinite-horizon value.
5. Local grid is 3 seeds x 100k steps; the 8-seed grid is in the Kaggle notebook (not run yet). Probe uses only 24 states, so per-epoch bias has visible noise.

## Entry 1 - paper notes

Q-learning target Y^Q = R + gamma max_a Q(S',a;theta) (Eq 2) uses one set of values both to select and to evaluate, so noise in Q is turned into upward bias: E[max_a Q] >= max_a E[Q]. Thrun and Schwartz bound it by gamma*eps*(m-1)/(m+1) for uniform error in [-eps,eps] on m actions. Double Q-learning (Eq 4) decouples selection from evaluation with two sets of weights. Double DQN (Eq 5) uses the *online* net theta to pick the action and the *target* net theta^- (already present in DQN, Eq 3) to evaluate:

    Y^DQN    = R + gamma * max_a Q(S',a;theta^-)
    Y^Double = R + gamma * Q(S', argmax_a Q(S',a;theta); theta^-)

One line of change, no new parameters. Theorem 1: if all true action values equal V* and errors are unbiased but not all zero, Q-learning's max is biased up by at least sqrt(C/(m-1)) while Double Q-learning's lower bound on absolute error is zero. Fig 3 shows DQN's estimates far above the true discounted return on several Atari games and Double DQN's near it; Double DQN also scored higher (median normalised 241% -> 330% in the paper).

Easy-to-miss: Double target <= DQN target elementwise (the target net's value at an arbitrary action cannot exceed its max); they are equal when theta == theta^- (same net selects and evaluates, so the Double target is the max). Terminal: y = r.

## Entry 2 - implementation and gradcheck

`dqn.py`: `dqn_target` (Eq 3), `double_target` (Eq 5), replay, env wrapper keeping raw simulator state, `policy_states` + `true_returns` (the probe). `train.py`: both algos in the loop; every batch also computes both targets so `target_gap_dqn_minus_ddqn` (mean y_DQN - y_Double, always >= 0) is logged for either algo. 33 wandb keys per epoch (project papers-from-scratch, group 38_double_dqn, offline).

Gradcheck (`test_gradcheck.py`, float64, central differences, pass if median rel error < 1e-6 per tensor): the numeric loss recomputes the **whole target at every perturbed theta, including the argmax selection**. y is piecewise constant in theta (discrete argmax, frozen theta^-), so the full derivative equals the semi-gradient `td_loss` computes with y held constant. Both DQN and Double paths pass, medians 1e-10 to 2e-9 (`logs/gradcheck.json`). Test batch has theta^- != theta, 6 of 16 rows where the targets differ (asserted), plus asserted identities: Double <= DQN, equal when theta == theta^-, y = r on terminals.

eps sweep on the double path (`figures/gradcheck_summary.png`): median error falls 1e-13 (eps 1e-2) .. rises 6e-7 (eps 1e-9, round-off), minimum region 1e-4..1e-6. The **max** error is 0.93 at eps 1e-2 and 0.15 at 1e-3: at large steps the perturbation flips an argmax in some row, y jumps, and the finite difference sees the kink. Max drops to 2e-9 at 1e-4. That is the double-Q selection showing up in the gradcheck, as expected. One coordinate hit 1.6e-5 at eps 1e-6 (a near-tie argmax), median still 1.7e-9.

## Entry 3 - runs (2026-12-24)

`run_all.sh`: 3 seeds x {CartPole, Acrobot} x {DQN, Double DQN}, 100k steps, ~1.5-1.8 min per run. Logs `logs/*.json|log`, table `logs/results_table.md`, figures `figures/` (`bias.png`, `estimate_vs_truth.png`, `return.png`, `avg_max_q.png`, `target_gap.png`). Final eval = 100 episodes, eps 0.05.

| env | algo | seeds | final eval mean | final bias (max Q - true) | mean bias, 2nd half | frac states overestimated, 2nd half |
|---|---|---|---|---|---|---|
| Acrobot | DQN | 3 | -89.7 | 5.54 | 2.63 | 0.45 |
| Acrobot | Double DQN | 3 | -88.8 | 2.82 | 3.91 | 0.43 |
| CartPole | DQN | 3 | 500.0 | -0.49 | -0.06 | 0.46 |
| CartPole | Double DQN | 3 | 447.3 | -2.87 | -1.67 | 0.37 |

## Entry 4 - what this does and does not show

- **The paper's headline effect is NOT reproduced here.** In these small settings DQN with a target network is close to unbiased once trained: mean bias in the second half is -0.06 (CartPole) and +2.6 (Acrobot, against values of about -40), and Double DQN is within noise of it (-1.7, +3.9). With 3 seeds, 24 probe states and bias std of several units per epoch, no difference between the arms in bias is supported by this data.
- Early in training both arms are strongly biased but in opposite directions per env: CartPole **under**estimates (bias about -50 at 4k steps, value not yet propagated), Acrobot **over**estimates (+80..+100: Q near -1.5 while the policy still never reaches the goal and truly gets about -99). That Acrobot early overestimation is large and identical for both arms, so it comes from bootstrapping on untrained values, not from the max operator alone.
- The mechanism itself is visible: the per-batch gap mean(y_DQN - y_Double) is positive throughout (about 0.03-0.05 per sample on rewards of size 1), i.e. selection by the target net does pick higher values than evaluation by the target net at the online net's argmax. It is small next to the Q scale (~90 on CartPole), consistent with the small net bias.
- Returns: CartPole DQN reaches 500 on all 3 seeds; Double DQN on 2 of 3 (one seed ended at 343 with 100-episode eval, same-length training); on Acrobot the arms are indistinguishable (-89.7 vs -88.8). Three seeds cannot say Double DQN is worse; it certainly did not help here. The paper's gains come from Atari, where the action space, value scale and noise are larger.
- Open: the 8-seed notebook grid will tighten these; if the bias gap is real but small it needs more probe states than 24.

---

## Entry 4 — Kaggle 8-seed grid (2026-12-24)

`pfs38-ddqn-cpu`: 8 seeds x 2 arms x 2 envs, 100k steps each. Raw logs `logs_kaggle/`, figures `figures_kaggle/`, table `logs_kaggle/results_table.md`.

| env | algo | final eval (100 eps) | final bias (max Q - true return) | mean bias, 2nd half | frac states overestimated |
|---|---|---|---|---|---|
| CartPole | DQN | 467.6 | +5.53 | +3.57 | 0.58 |
| CartPole | Double DQN | 492.5 | -5.42 | -1.63 | 0.39 |
| Acrobot | DQN | -89.7 | +9.00 | +7.07 | 0.49 |
| Acrobot | Double DQN | -98.3 | +6.19 | +5.89 | 0.51 |

Reading: with 8 seeds the paper's direction shows up in the bias: plain DQN overestimates more than Double DQN on both envs (CartPole +3.6 vs -1.6, Acrobot +7.1 vs +5.9 in the second half), and Double DQN even tips to underestimation on CartPole. Returns do not follow cleanly: Double DQN is better on CartPole (492.5 vs 467.6) and worse on Acrobot (-98.3 vs -89.7). I did not compute confidence intervals, so I do not claim the return differences are real. This supersedes the 3-seed null read in Entry 3 for the bias direction only.

## Entry 5 - pre-registered follow-up (issue #115, Kaggle pfs38-ddqn-seeds30)

Bar posted before the runs. Fig 1: met (single bias 0.545 to 3.249, max 2.0 SE from exact; double within 1.8 SE of 0). Fig 2: met (single 0.612 / 0.473 / 3.349 vs paper 0.61 / 0.47 / 3.35; double -0.021 / +0.016 / -0.016). CartPole, seeds 100-129, 30 per arm: bias DQN +4.83 +- 4.54, Double DQN -1.02 +- 4.70, diff 5.85, CI [3.57, 8.14], Welch p 8e-6: met. Exploratory: Acrobot bias no difference (8.06 vs 8.56, p 0.76); returns no resolved difference. 120/120 jobs ok. Raw: logs_seeds30/. Atari not attempted.
