# 35 - Asynchronous Methods for Deep RL (A3C)

Mnih et al. 2016, arXiv:1602.01783. Issue #74 (task issue; #30 is the roadmap item). Numpy only for the learner (manual backward, own shared RMSProp); gymnasium is only the simulator. Workers are real processes (`multiprocessing`, spawn) writing lock-free into shared memory.

## Deviations first

1. **Environments:** CartPole-v1 and Acrobot-v1 (discrete actions, CPU budget). The paper uses Atari, TORCS, MuJoCo, Labyrinth.
2. **Network:** MLP, tanh trunk 64-64 shared by a softmax policy head and a linear value head ("non-output layers shared", Sec 4), not the Atari conv net. All parameters live in ONE flat float64 vector, so the shared copy is one `RawArray`.
3. **Segments are fixed length** (n steps, crossing episode ends with done masks), not "until terminal or t_max". For n=1 and n=5 this changes nothing about the estimator; it keeps the batch shape fixed.
4. **Loss is a batch mean** over the segment (the paper sums), and RMSProp eps is 1e-5 (the paper's eps is larger and was tuned for summed Atari gradients). Value loss weight 0.5. RMSProp alpha 0.99, entropy beta 0.01, gamma 0.99, lr 1e-3 annealed linearly to 0 over the step budget (paper: sampled lr, annealed to 0), no gradient clipping.
5. **Time-limit truncation** (500 steps) is not a terminal: the n-step return bootstraps with V(true last obs). Checked against a brute-force return.
6. **Observation scaling:** each dimension divided by its std under a uniform-random policy (3000 steps, fixed seed, identical in every process). Replaces running observation normalisation, which would need shared statistics. Acrobot needs it (angular velocities reach 28).
7. **Acrobot only:** policy-head init gain 1.0 instead of 0.01 (see Entry 4). Everything else is identical across envs.
8. **A2C comparison runs in ONE process** (n envs in lockstep, one batched update, same RMSProp). "workers" for A2C means envs, not processes.
9. **Wall clock** starts after every worker has built its env (process start-up not counted). Evaluation of speed uses the first training episode where the mean of the last 50 training returns reaches the threshold (CartPole 195, Acrobot -100); the final policy is also scored by 20 greedy episodes.

## Entry 1 - paper notes

Sec 3-4. Four asynchronous variants (1-step Q, n-step Q, 1-step Sarsa, A3C). Several actor-learners, each with its own env copy, run in parallel on one CPU machine; the decorrelation of experience from parallel actors replaces the replay buffer. Algorithm S3 (A3C, per thread): theta' = theta; roll out up to t_max steps; R = 0 (terminal) or V(s_t; theta'_v); for each step back to start R = r + gamma R; accumulate d theta' += grad log pi(a|s; theta') (R - V(s; theta'_v)) + beta grad H, and d theta_v += d (R - V)^2 / d theta'_v; then apply the accumulated gradient asynchronously to the shared theta. Gradients are computed at the stale local copy theta' and applied to whatever theta is now: that is the whole Hogwild assumption. Optimisation: non-centered RMSProp g = alpha g + (1-alpha) dtheta^2, theta <- theta - eta dtheta / sqrt(g + eps) (Eq. S2/S3), in three flavours (momentum SGD, per-thread g, shared g; shared g was the most robust in Fig. S5). I implement shared g. Headline claims I can test at this scale: (a) parallel actors give near-linear speedup in wall-clock (paper Table 2/Fig 4), (b) they do not cost much in data efficiency, (c) n-step beats 1-step (Fig 1 style), (d) entropy regularisation helps exploration.

## Entry 2 - implementation and gradcheck

`a3c.py`: flat-parameter `Net`, `a3c_loss` (policy gradient with a stop-gradient advantage, value MSE, entropy bonus; analytic grad for logits, value, trunk), `nstep_returns`, `Roll` (env stepping), `rmsprop` (the shared-memory update), `greedy_eval`, `first_hit`. `train.py`: A3C (processes, shared theta and g, shared step and episode counters, per-worker EMA stats, wandb from the parent) and A2C. `run_kaggle.py`: job grid + smoke. `figures.py`: figures and `results_table.md`.

Gradcheck (`test_gradcheck.py`, float64, 5-point central difference eps 1e-3 for the per-tensor check, rel = |a-n|/max(|a|,|n|,1e-8), pass if median < 1e-6 per tensor), beta in {0, 0.01, 0.5}, all 8 tensors (both trunk layers, both heads): medians 5e-14 to 1.3e-11 (`logs/gradcheck.json`, `logs/gradcheck.log`, `figures/gradcheck_summary.png`). Extra checks: gradient with the advantage computed inside (adv=None) equals the gradient with the advantage frozen at its value, max diff 0.0 (the stop-gradient semantics); n-step return vs a brute-force double loop with terminals and truncations, max diff 6.7e-16.

**Noise vs bug (eps sweep + negative control).** 2-point central difference, eps from 1e-1 to 1e-12, worst per-tensor median error. Correct gradient: a V with floor 4.7e-10 at eps 1e-5. Three injected bugs show a flat floor that never moves with eps: entropy gradient dropped 9.5e-2, value-head gradient not sent into the trunk 1.1, softmax "-p" term of dlogp/dz forgotten 0.56. All three exceed 1e-4 and 100x the correct floor, which the test asserts.

Bug I hit in my own harness first: the first gradcheck failed at 1e-5..1e-6 relative error for every eps because `check()` copied `net.G[k]` AFTER earlier tensors had run finite-difference evaluations, and every evaluation overwrites `net.G`. The analytic gradient was stale (taken at a perturbed point, error ~eps). Fixed by snapshotting all gradients before any perturbation. Lesson: a gradcheck that fails with an error that scales with eps is a harness bug, not a model bug.

## Entry 3 - CartPole, local run (2026-12-24, Mac, one run at a time for speedup)

Raw logs `logs/local-cartpole-*.json|.log`, figures `figures/local-cartpole_*.png`, table `logs/local-results_table.md`. 3 seeds per arm. Speedup arms: stop when mean of last 50 training returns >= 195; ablation arms: A3C 2 workers, fixed 150k steps.

| arm | runs reaching 195 | wall to 195 (s) | env steps to 195 | throughput (steps/s) |
|---|---|---|---|---|
| A3C 1 worker | 3/3 | 3.7 +- 0.5 | 56738 +- 8439 | 15269 |
| A3C 2 workers | 3/3 | 2.2 +- 0.2 | 57693 +- 4485 | 26482 |
| A3C 4 workers | 3/3 | 1.6 +- 0.1 | 60172 +- 1337 | 36627 |
| A2C 1 env | 3/3 | 3.3 +- 0.4 | 56738 +- 8439 | 17263 |
| A2C 2 envs | 3/3 | 1.8 +- 0.3 | 51800 +- 3562 | 28980 |
| A2C 4 envs | 3/3 | 1.2 +- 0.1 | 54073 +- 7175 | 45884 |

- **Speedup (claim a):** A3C throughput 1.00x, 1.73x, 2.40x for 1, 2, 4 workers; wall-clock to 195 shrinks 1.7x at 2 and 2.3x at 4. Sub-linear: the Mac was loaded by other jobs, 4 workers share the cores with the parent poller, and each segment does a lock-free write of the whole parameter vector.
- **Sample efficiency (claim b):** steps to 195 are flat in the worker count (57k, 58k, 60k): within the seed spread, parallel actors cost essentially no data efficiency here. Gradient staleness (|theta_now - theta'| / |theta'| at apply time, mean over logged rows): 0.0000 (1 worker), 0.0006 (2), 0.0032 (4), max 0.0146. Stale updates are tiny at this scale, which is why Hogwild is harmless.
- **Sanity check:** A3C with 1 worker and A2C with 1 env are the same algorithm; they hit 195 at the identical step and episode (54175, episode 488, seed 0). The two code paths agree.
- **A2C vs A3C (the honest finding):** A2C is faster in wall-clock and throughput at every width even though it uses ONE core. With a 64-unit MLP and a pure-python env, per-step cost is dominated by numpy call overhead, and one batched forward over 4 envs amortises it, so batching beats extra processes here. A3C's processes buy core usage, not speed per core. I expect A3C to pull ahead with a heavier network or env step; I did not test that.

Ablations (A3C 2 workers, 150k steps, 3 seeds; AUC = mean of the 50-episode training return over the run; threshold hit = first reach of 195):

| arm | seeds hitting 195 | AUC | steps to 195 (mean) | final-50 return |
|---|---|---|---|---|
| n=1 | 3/3 | 328 +- 35 | 21948 | 454 +- 59 |
| n=5 (base) | 3/3 | 197 +- 5 | 55040 | 277 +- 28 |
| n=20 | 3/3 | 156 +- 7 | 94700 | 218 +- 22 |
| beta=0 | 3/3 | 215 +- 23 | 56163 | 299 +- 68 |
| beta=0.01 (base) | 3/3 | 197 +- 5 | 55040 | 277 +- 28 |
| beta=0.05 | 3/3 | 188 +- 6 | 58773 | 242 +- 15 |

- **n-step (claim c) comes out OPPOSITE to the paper:** here 1-step beats 5-step beats 20-step at a fixed sample budget. My reading, not tested separately: loss is a batch mean and RMSProp normalises step size, so the number of updates (5x more at n=1) dominates; CartPole's reward is dense and its horizon short, so the bias of a 1-step bootstrap costs little while the variance of a 20-step return costs a lot. The paper's Atari result is a different regime. Three seeds, one env; do not generalise.
- **Entropy (claim d) does not help on CartPole:** beta 0 is slightly better than 0.01, 0.05 slightly worse (AUC 215 / 197 / 188, spread overlaps for the first two). The paper's own justification (premature convergence on hard-exploration tasks) does not apply to an easy task. The final policy entropy hardly differs between the three arms (0.568 / 0.582 / 0.565 nats, mean of last 3 log rows), so at these settings the bonus changes the return curve more than the entropy level.

## Entry 4 - Acrobot, what did not work and what did (2026-12-24)

Acrobot-v1 has reward -1 per step and the goal is rarely reached by a uniform random policy: measured 1 success in 100 random episodes (mean return -499.96). Once the value net learns V = -1/(1-gamma) = -100 everywhere, the advantage is exactly 0 and the gradient vanishes: a fixed point. First tuning attempts, all 300k-1.5M steps, 2-4 workers, never left it (final greedy eval -500 in every run): eps 1e-5 / 1e-8 / 1e-2, lr 3e-4..3e-3, beta 0 / 0.05, gamma 0.999, n=20, per-segment advantage normalisation, time-limit-as-terminal. Two changes mattered: (1) observation scaling by random-policy std (before it I divided by the observation-space bounds, which squeezed the velocities to ~0.05); (2) policy-head init gain 1.0, so the initial policy is a random but state-dependent function, not uniform noise. With both, the only runs that ever reached -100 were synchronous: a 16-env A2C (415k steps) and a 4-env A2C, seed 1 (348k steps, greedy eval -83); the 4-env A2C seed 0 did not, and three A3C tries (2 x 4 workers, 1 x 2 workers, 1.5M steps each) stayed at -500. Learning on Acrobot with this setup is luck-driven (sparse first success), so the table reports "runs reaching the threshold" next to every time. Tuning runs were scratch and are not committed; only the settings that survived are in the code.

Local Acrobot speedup run (`logs/localac-*`, 1 seed, 45 s cap per job, so ~0.8M-1.5M steps): NO arm reached -100 (0/1 everywhere). Throughput only: A3C 18.4k / 25.7k / 34.4k steps/s for 1/2/4 workers (1.00x / 1.40x / 1.87x), A2C 19.2k / 25.3k / 33.6k. So the Acrobot numbers worth reading are the throughputs, not the learning. The full Acrobot grid (2 seeds, 3 min cap, plus ablations) is in the Kaggle notebook and has NOT run.

## Entry 5 - wandb

`--wandb` logs once a second from the parent (project papers-from-scratch, group 35_a3c, offline by default): 26 distinct keys per row (global_step, wall_s, episodes, steps_per_s, steps_per_s_per_worker, lr, theta_norm, rms_g_mean, staleness, rel_step, worker_steps_min, worker_steps_max, worker_imbalance, ep_ret_mean50, ep_ret_max50, ep_ret_min50, ep_ret_last, ep_len_mean50, entropy, value_loss, pg_loss, adv_std, adv_mean, value_mean, explained_var, grad_norm), plus an episode-return histogram and the summary (final_eval_mean/std/min, steps, wall_s). Offline run directories are gitignored; the same rows are in each `logs/*.json` under `hist`.

## What is and is not done

Done and run locally: gradcheck + negative control, CartPole speedup (A3C and A2C, 1/2/4), n-step and entropy ablations, Acrobot throughput. NOT run: Acrobot to threshold, Acrobot ablations, 5 seeds per CartPole arm. Those are in the Kaggle CPU notebook (`tools/kaggle/queue/35_a3c/`, queued, not launched). Hogwild runs are not bit-reproducible by design (1 worker is: see the sanity check).

## Entry 5 - Kaggle run (2026-12-24)

Kaggle CPU `pfs35-a3c-cpu`, 2 seeds on Acrobot, 5 seeds on CartPole, MLP actor-critic with manual backward, Hogwild A3C vs synchronous A2C. Raw per-run json and logs in `logs_kaggle/`, table `logs_kaggle/results_table.md`, figures `figures_kaggle/`. Threshold: mean of last 50 training episodes >= 195 (CartPole), >= -100 (Acrobot). wandb sync was not available on Kaggle. Throughput numbers are from a shared Kaggle CPU with unknown core count, so speedups are indicative only.

**CartPole (5 seeds, every run reaches the threshold):**

| arm | wall-clock to 195 (s) | env steps to 195 | throughput (steps/s) |
|---|---|---|---|
| A2C 1 worker | 10.6 +- 1.9 | 51,128 | 4,845 |
| A2C 2 workers | 6.5 +- 0.9 | 50,658 | 7,820 |
| A2C 4 workers | 4.9 +- 0.4 | 57,020 | 11,725 |
| A3C 1 worker | 10.5 +- 1.8 | 51,128 | 4,860 |
| A3C 2 workers | 6.8 +- 0.7 | 60,933 | 8,837 |
| A3C 4 workers | 4.6 +- 0.9 | 47,372 | 10,158 |

- A3C and A2C with one worker hit the threshold at the identical step (51,128), as they should (sanity check).
- Wall-clock to threshold falls about 2.3x going from 1 to 4 workers for both. **A3C gains no wall-clock edge over batched A2C** here; A2C's throughput is actually higher at 4 workers (11.7k vs 10.2k steps/s). The paper's claim is about Atari at scale; this does not support async over sync at this size.
- n-step (A3C, 2 workers, entropy 0.01): n=1 is best (final50 450 +- 74, steps to threshold about 24k), then n=5 (261, 52k), then n=20 (221, 105k). This is the opposite of the paper's n=5 default being better, and shows 1-step TD works best on CartPole.
- Entropy bonus: beta 0 / 0.01 / 0.05 reaches 5/5 with final50 311 / 261 / 272, with large seed spread (+- 95 for beta 0). No benefit from the entropy bonus can be claimed.

**Acrobot (2 seeds): essentially unsolved.** No speedup-grid run reached -100 (0/2 for every A2C and A3C arm, final scores around -500, i.e. the episode time limit). Only n=20 reached it in 1 of 2 seeds (after 382k steps; final50 -295 +- 205). The paper-style speedup and ablation conclusions cannot be drawn on Acrobot. The earlier local runs also had A2C reach threshold in 2 tuning tries and A3C in none (Entry 4), so this env needs tuning I did not do.

The table's Acrobot "nan" cells are the tool's statistics over zero successful runs, not missing data.
