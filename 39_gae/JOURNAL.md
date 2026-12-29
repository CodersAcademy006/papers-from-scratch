# 39 - High-Dimensional Continuous Control Using Generalized Advantage Estimation

Schulman, Moritz, Levine, Jordan, Abbeel 2015, arXiv:1506.02438. Issue #34. Numpy only for the learner and both backward passes; Gymnasium only as the simulator.

## Deviations first

1. **No trust region.** The paper uses TRPO for the policy and a trust-region fit for the value function. Here: vanilla policy gradient, one Adam step per batch for the policy (lr 1e-2), 10 Adam steps per batch for the value net (lr 1e-2). This isolates the estimator, which is what the paper's Sec. 3 is about, but the absolute returns are not comparable with the paper.
2. **No 3D locomotion.** The paper's tasks (MuJoCo biped, quadruped, stand-up) are not reproduced. Real environments used: CartPole-v1 and Acrobot-v1 (discrete actions, categorical policy). Pendulum was skipped because it needs a Gaussian head.
3. Advantages are standardised per batch before the policy loss (common practice, not in the paper). The raw advantage std is logged (`adv_raw_std`).
4. Value target is the lambda=1 discounted return of the batch (bootstrapped by V at the batch edge and at CartPole truncation), like the paper's Monte-Carlo-return regression; the value net outputs V/(1/(1-gamma)) so the loss is O(1) for every gamma.
5. Policy 4-32-32-A and value 4-32-32-1, tanh, hand-written backward. Batch 2000 steps, 40 iterations (CartPole) and 60 (Acrobot) locally; 60 and 100 in the Kaggle notebook. Return is the stochastic training return, no separate evaluation episodes.
6. Local sweep seed counts: CartPole 8 seeds, Acrobot 3 seeds. The 10-seed sweep is queued as a Kaggle CPU notebook (`tools/kaggle/queue/39_gae/`, not launched), so there are no Kaggle numbers in this entry.
7. wandb (project papers-from-scratch, group 39_gae, offline, not synced from this Mac): the first seed of every config and the estimator study. All seeds are in `logs/*.json`.

## Entry 1 - paper notes

Policy gradient g = E[sum_t Psi_t grad log pi(a_t|s_t)] (Eq. 1); Psi_t = A^pi is almost the lowest variance choice. Discounting is treated as a variance-reduction parameter gamma (Eq. 4-6). Proposition 1: Q_t(unbiased) - b_t(earlier vars) is gamma-just. TD residual delta_t = r_t + gamma V(s_{t+1}) - V(s_t). k-step estimates A^(k)_t = sum_{l<k} gamma^l delta_{t+l} (Eq. 11-14); k -> inf gives the empirical return minus V(s_t) (Eq. 15). GAE(gamma, lambda) = (1-lambda) sum_k lambda^(k-1) A^(k) = sum_l (gamma lambda)^l delta_{t+l} (Eq. 16). Special cases: lambda=0 is delta_t (low variance, biased unless V = V^{pi,gamma}), lambda=1 is the gamma-discounted return minus V (gamma-just for any V, high variance). gamma sets the scale of V^{pi,gamma} and always biases the gradient when < 1; lambda < 1 only biases when V is inaccurate, so the best lambda is lower than the best gamma (paper, Sec. 3).

Easy-to-miss: the recursion has to be cut at episode ends, V(terminal) is 0, but a time-limit truncation is not terminal (CartPole's 500-step cap bootstraps through V(s_next)); and the same holds at the edge of a rollout batch.

## Entry 2 - implementation and gradcheck (2026-12-24)

`gae.py`: `gae_recursion` (backward loop), `gae_direct` (explicit sum of Eq. 16), `gae_kstep` (the (1-lambda) sum lambda^(k-1) A^(k) definition, with the leftover weight on the last k-step term at an episode end); MLP with manual backward, Adam, policy loss (-mean A log pi) and value loss with hand gradients; vanilla PG training loop.

`test_gradcheck.py` (float64, `logs/gradcheck.json`, `figures/gradcheck_summary.png`):
- Recursion vs direct sum vs k-step mixture for all 18 (gamma, lambda) pairs of the sweep on 300 random deltas with random episode ends: worst abs diff 3.2e-14. lambda=0 equals delta (diff 0), lambda=1 equals discounted return minus V (1.2e-14).
- Central-difference gradcheck of L = L_policy + 0.5 L_value over all 12 tensors of both nets, 25 random coordinates per tensor, eps sweep. Worst tensor-median relative error: 6.2e-5 (eps 1e-2), 5.6e-7 (1e-3), 4.9e-9 (1e-4), 1.8e-10 (1e-5), 1.7e-9 (1e-6), 2.2e-8 (1e-7). U-shaped as expected: truncation error falls with eps, round-off rises below 1e-5. Pass rule: median < 1e-6 at eps 1e-4, 1e-5, 1e-6.
- numpy 2.1 + Accelerate on this Mac prints spurious "divide by zero / overflow in matmul" RuntimeWarnings from `h.T @ d`; every gradient is finite and the check passes, so these are the known false-positive FP flags and not a bug. Not suppressed in the committed scripts.

## Entry 3 - lambda x gamma sweep (local)

Setup: vanilla PG + GAE, Adam, no trust region; gamma in {0.96, 0.99, 0.995}, lambda in {0, 0.5, 0.9, 0.95, 0.99, 1}. Table cell = return of the last 5 iterations (mean +- std over seeds). Curves: `figures/local_*_curves.png`, heatmaps `*_heatmap.png`, diagnostics (raw advantage std, value explained variance, grad norm) `*_diagnostics.png`; tables `logs/local_*_table.md`, per-run histories `logs/local_*_g*_l*_s*.json`.

CartPole-v1, 40 iterations x 2000 steps, 8 seeds (cap 500):

| gamma \ lambda | 0 | 0.5 | 0.9 | 0.95 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| 0.96 | 211 +- 114 | 277 +- 106 | 294 +- 110 | 449 +- 75 | 439 +- 76 | 462 +- 43 |
| 0.99 | 309 +- 150 | 316 +- 109 | 482 +- 43 | 499 +- 2 | 497 +- 5 | 500 +- 1 |
| 0.995 | 243 +- 113 | 273 +- 131 | 481 +- 34 | 477 +- 60 | 497 +- 7 | 493 +- 15 |

Acrobot-v1, 60 iterations x 2000 steps, 3 seeds (higher is better, -500 = never reaches the goal):

| gamma \ lambda | 0 | 0.5 | 0.9 | 0.95 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| 0.96 | -100 +- 5 | -88 +- 2 | -84 +- 1 | -88 +- 5 | -93 +- 10 | -92 +- 4 |
| 0.99 | -85 +- 1 | -90 +- 8 | -82 +- 2 | -84 +- 1 | -84 +- 2 | -86 +- 1 |
| 0.995 | -91 +- 5 | -84 +- 0 | -84 +- 1 | -84 +- 2 | -86 +- 3 | -86 +- 4 |

What it says, without over-reading:
- On CartPole lambda=0 is clearly worst at every gamma (211-309) and lambda >= 0.9 saturates near the cap. gamma = 0.96 is the weakest row, in line with the paper's point that gamma < 1 biases the gradient (effective horizon 25 steps on a 500 step task).
- The paper finds the best lambda below the best gamma (0.96-0.99 with gamma 0.99-0.995). Here lambda 0.95-1 is best on CartPole, and the differences between 0.95, 0.99 and 1 are inside one std at 8 seeds. CartPole with a small net and an accurate value fit is too easy to show the interior optimum; the variance cost of lambda=1 shows up in the estimator study below rather than in the final return.
- Acrobot is flat in lambda except at the edges (lambda=0 at gamma 0.96 is the worst, -100); with 3 seeds and std 1-5 only that edge is distinguishable. Nothing else is claimed.
- Not tested: more iterations, other learning rates, entropy bonus, no advantage standardisation (it would change the lambda picture because it removes the advantage scale that grows with lambda).

## Entry 4 - bias and variance of the estimator (local)

`estimator_study.py`, `figures/local_estimator_bias_variance.png`, `figures/local_estimator_frontier.png`, `logs/local_estimator_study.json`, `logs/local_estimator_table.md`.
Setup: CartPole-v1 physics, state set via `env.unwrapped.state`. pi = a short-trained policy (mean episode length 50, so all rollouts end before H = 250, 0% hit H). 100 states sampled from pi, both actions. For each (s, a): K = 40 continuation rollouts give the mean and variance of A_hat_0(gamma, lambda) = sum (gamma lambda)^l delta_l; K_ref = 80 independent rollouts give the reference Q_ref (discounted return, no bootstrap), A_ref = Q_ref(s,a) - sum_b pi(b|s) Q_ref(s,b). V is fitted to pi's discounted returns at two qualities: "rough" (15 Adam steps) and "fitted" (600 steps). Squared biases are corrected for the sampling noise of both means and clipped at 0 (uncorrected values are in the json as `*_raw`), so "0.00" means below the noise floor, not exactly zero.

Two bias numbers: raw bias against A_ref, and action-centred bias (subtract the pi-weighted mean over actions of the estimate). Any error that depends only on s drops out of the policy gradient, so the centred one is what matters; GAE(gamma, 1) = return - V(s) has a raw bias of V^pi(s) - V(s) (nonzero, shown) but a centred bias of 0 (theory, Eq. 18, confirmed: 0.00 in every row).

| V | gamma | lambda | centred bias RMS | std | RMSE |
|---|---|---|---|---|---|
| rough | 0.99 | 0 | 2.58 | 0.00 | 2.58 |
| rough | 0.99 | 0.5 | 2.27 | 0.71 | 2.38 |
| rough | 0.99 | 0.9 | 1.74 | 1.79 | 2.50 |
| rough | 0.99 | 0.95 | 1.24 | 2.61 | 2.89 |
| rough | 0.99 | 0.99 | 0.00 | 6.15 | 6.15 |
| rough | 0.99 | 1 | 0.00 | 8.92 | 8.92 |
| fitted | 0.99 | 0 | 0.00 | 0.00 | 0.00 |
| fitted | 0.99 | 0.9 | 0.00 | 3.40 | 3.40 |
| fitted | 0.99 | 0.95 | 0.00 | 4.70 | 4.70 |
| fitted | 0.99 | 1 | 0.00 | 8.92 | 8.92 |

(All 36 rows: `logs/local_estimator_table.md`.) Findings:
- **The classic shape appears.** With a rough V, centred bias falls from 2.58 (lambda 0) to 0 (lambda >= 0.99) while std rises from 0 to 8.9; RMSE is minimised at an intermediate lambda (0.5 at gamma 0.99: 2.38 against 2.58 at lambda 0 and 8.92 at lambda 1; at gamma 0.96 the minimum is also lambda 0.5, RMSE 0.90).
- **Variance grows with gamma too:** at lambda=1 the std is 2.2, 8.9, 12.3 for gamma 0.96, 0.99, 0.995, so gamma pushes variance up as the horizon grows, and the rough-V bias at lambda=0 grows with it (1.06, 2.58, 3.17).
- **With an accurate V the bias is already under the noise floor at lambda=0** (except gamma 0.96, 0.21), so lambda only costs variance; the best lambda moves toward 0 as V improves. This is the paper's argument that lambda < 1 buys variance at little bias when V is decent.
- **std at lambda=0 is exactly 0** because CartPole's dynamics and reward are deterministic: delta_0 depends on (s, a) only. In a stochastic task that term would not vanish; this is a property of the environment, not of the estimator.
- Caveats: one policy, one seed (0), 100 states, K = 40/80, noise correction is approximate (independence of the baseline term assumed), horizon cut at 250 (never reached here). The reference ignores the tail beyond H.

## Bugs and lessons while building
- Python gymnasium was not installed for any system python; a venv with `--system-site-packages` + gymnasium 1.4.0 was used.
- First draft of the batched rollouts created fresh gym envs per call (tens of thousands of `gym.make`); replaced with a reusable pool of unwrapped envs.
- `wandb sync --sync-all` no longer exists in wandb 0.31 (found when executing the notebook cells locally); the notebook now runs `wandb sync --sync-all || wandb sync --yes`.
- The multi-seed sweep runs per-seed training in a process pool; seed-major ordering means a deadline hit leaves complete seeds rather than half-filled grids, and jobs past the deadline are skipped.

---

## Entry 4 — Kaggle sweep, PARTIAL (2026-12-24)

Notebook `pfs39-gae-cpu` (4 procs, 120 min deadline) hit its deadline before finishing the planned 10 seeds x 18 configs x 2 envs. What finished: **3-4 seeds per config**, and for CartPole at gamma 0.99 only lambda 0 and 0.5 (the 0.99 row is mostly missing). Raw logs `logs_kaggle/`, figures `figures_kaggle/`. The tables the figure script wrote show NaN (it picked up empty runs), so I recomputed them from the raw json: `logs_kaggle/kaggle_tables_recomputed.md`. Numbers are final return, mean of the last 5 iterations, mean +- std (n seeds).


cartpole final return (mean of last 5 iters), mean +- std (n seeds)

| gamma \ lambda | 0.0 | 0.5 | 0.9 | 0.95 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|
| 0.96 | 300 +- 136 (4) | 432 +- 62 (4) | 486 +- 20 (4) | 499 +- 2 (4) | 490 +- 17 (4) | 365 +- 146 (4) |
| 0.99 | 278 +- 163 (4) | 500 +- 0 (1) | - | - | - | - |
| 0.995 | 170 +- 80 (4) | 390 +- 69 (4) | 422 +- 135 (4) | 500 +- 0 (4) | 500 +- 0 (4) | 495 +- 9 (4) |

acrobot final return (mean of last 5 iters), mean +- std (n seeds)

| gamma \ lambda | 0.0 | 0.5 | 0.9 | 0.95 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|
| 0.96 | -108 +- 34 (4) | -261 +- 180 (4) | -83 +- 2 (3) | -90 +- 5 (3) | -88 +- 2 (3) | -84 +- 1 (3) |
| 0.99 | -82 +- 2 (3) | -91 +- 4 (3) | -84 +- 1 (3) | -85 +- 1 (3) | -83 +- 1 (3) | -91 +- 7 (3) |
| 0.995 | -86 +- 2 (3) | -85 +- 3 (3) | -83 +- 1 (3) | -84 +- 1 (3) | -87 +- 2 (3) | -84 +- 3 (3) |

Reading: on CartPole lambda 0 is clearly worst (170-300) and lambda 0.9-0.99 reaches 420-500; gamma 0.96 and 0.995 agree. lambda=1 (Monte-Carlo) is worse than 0.95-0.99 at gamma 0.96 (365 vs ~495) but not at 0.995, with n=4 so I do not claim a sharp interior optimum. Acrobot is flat in lambda for gamma 0.99 and 0.995, and only lambda 0 / 0.5 at gamma 0.96 are clearly worse. Small n, so treat these as direction only.

---

## Entry 5 - TRPO on the paper's cart-pole setting (2026-12-29, issue #124)

Bar was written in issue #124 before any run. `trpo.py`: conjugate gradient + Fisher-vector product by hand (forward-mode Jacobian-vector product, then the existing backward pass), KL line search (delta 0.01), trust-region value fit (Gauss-Newton + CG, eps 0.01, step capped at the Gauss-Newton step). Linear policy, 4-20-1 tanh value net, 20 episodes per batch, max 1000 steps, advantages not standardised. Cart-pole is a vectorised numpy copy of the Barto equations, checked against Gymnasium (max state diff 1.2e-7, 0 termination mismatches on 2000 samples). Value net is updated after the policy step.

Checks (`test_trpo.py`, `logs/trpo_check.log`): FVP against finite-difference Hessian-vector product of the KL, worst rel err 4.4e-11; with the p p' term deliberately dropped the same check gives at least 0.57, so it does catch that bug. CG against dense solve 9.4e-14.

Sweep: gamma {0.96, 0.98, 0.99, 1} x lambda {0, 0.5, 0.9, 0.92, 0.96, 0.98, 0.99, 1}, seeds 0-19, 50 iterations, 640 of 640 runs, 811 s with 4 processes. Tables in `logs/trpo_tables.md`, per-run json in `logs/trpo/`, figure `figures/trpo_sweep.png`.

Result against the bar:
1. Checks: pass.
2. Best cell at iterations 16-20 is gamma 0.99, lambda 0.99 with 615 (>= 500): pass.
3. gamma 0.99, lambda 0.96: 533 vs 121 at lambda 0 (p = 0.0001), but 533 vs 536 at lambda 1 (p = 0.51): **missed**.

So lambda <= 0.5 is clearly bad, and I still cannot show that an intermediate lambda beats lambda = 1. Seed spread is large (std 300-400 at iteration 20, some seeds stuck), so 20 seeds resolve only big gaps. At iterations 46-50 lambda 0.96 reads 828 against 759 for lambda 1; that window was not the pre-stated one and I claim nothing from it. 3D locomotion not attempted, so the grade stays partial.
