# 36 - Proximal Policy Optimization (PPO)

Schulman et al. 2017, arXiv:1707.06347. Issue #31. Numpy only for the learner (manual backward, own Adam); gymnasium is only the simulator.

## Deviations first

1. **Environments:** CartPole-v1 (discrete, softmax policy) and Pendulum-v1 (continuous, Gaussian policy). The paper uses MuJoCo (1M steps) and Atari. LunarLander-v3 installs on CPU (`gymnasium[box2d]` built here) but I left it out to keep the CPU budget; Pendulum covers the continuous case.
2. **Ablation scope:** paper Table 1 compares no clip, clip eps 0.1/0.2/0.3, adaptive KL (dtarg 0.003/0.01/0.03), fixed KL (beta 0.3..10) on 7 MuJoCo tasks x 3 seeds. Local run here: clip 0.2 vs no clip vs adaptive KL (dtarg 0.01, beta0 1) on CartPole, 3 seeds, 100k steps. The wider grid (eps 0.1/0.3, fixed KL beta 1, 5 seeds, Pendulum) is in the Kaggle notebook and has NOT run yet.
3. **Implementation details the paper does not list but I use** (standard PPO practice): advantages normalised per minibatch, global gradient-norm clip 0.5, orthogonal init (policy head gain 0.01), separate policy and value networks (so c1 only scales the value term, 0.5), no entropy bonus (c2 = 0, as in the paper's MuJoCo setup), no lr annealing. Pendulum additionally: gamma 0.9, lr 1e-3, rewards x0.1, running observation normalisation, initial log-std -0.5.
4. Hyper-parameters follow Table 3 where they transfer: T x N = 256 x 8 = 2048 samples per iteration, 10 epochs, minibatch 64, Adam 3e-4, gamma 0.99, lambda 0.95.
5. Time-limit truncation (CartPole at 500 steps) is not a terminal: GAE bootstraps with V(last obs) and cuts the lambda-sum there (checked against a brute-force GAE).
6. Greedy evaluation (argmax / Gaussian mean) on a separate env copy, 50 episodes at the end of training.

## Entry 1 - paper notes

Policy gradient with several epochs on one batch is unsafe: the plain surrogate r_t(theta) A_t (r = pi_theta/pi_old) has no incentive to stop moving, so the policy walks far from pi_old (Sec 2). TRPO constrains KL (Eq. 4) or penalises it (Eq. 5, beta hard to pick). PPO Eq. 7: L_CLIP = E[min(r A, clip(r, 1-eps, 1+eps) A)], a pessimistic lower bound that only removes the incentive to push r out of the band in the direction that helps (A>0: r above 1+eps is flat; A<0: r below 1-eps is flat), but keeps the gradient when the move made things worse. Sec 4: adaptive KL penalty, d = E[KL(pi_old, pi)] after the update; d < dtarg/1.5 -> beta/2, d > 1.5 dtarg -> beta*2. Eq. 9: L = E[L_CLIP - c1 L_VF + c2 S]. Eq. 11-12: truncated GAE. Algorithm 1: N actors x T steps, K epochs of minibatch SGD/Adam, theta_old <- theta. Table 1 headline: no clip/penalty scores negative (-0.39) while clip 0.2 scores 0.82 and KL variants 0.62-0.74 (normalised score, MuJoCo).

Easy-to-miss points: the gradient of min(rA, clip(r)A) w.r.t. logp is r*A when the unclipped term is the smaller one (or equal) and exactly 0 otherwise; ties inside the band (r in [1-eps,1+eps]) must keep the gradient. In the KL mode the penalty is KL(old || new), not the reverse. The KL for the adaptive rule is measured on the whole batch after the K epochs, not on the last minibatch.

## Entry 2 - implementation and gradcheck

`nn.py`: tanh MLPs with hand backward, `ActorCritic` (softmax or Gaussian with free log-std), `ppo_loss` (clip | noclip | kl, value loss, entropy, analytic grads for logits, mean, log-std, value), Adam with grad-norm clip. `ppo.py`: env wrapper (auto-reset, truncation-aware), GAE, running obs normaliser. `train.py`: Algorithm 1, offline wandb (project papers-from-scratch, group 36_ppo, 33 logged keys per iteration). `run_all.sh`: local CartPole ablation. `run_kaggle.py` + notebook: full grid.

Gradcheck (`test_gradcheck.py`, float64, central difference eps 1e-6, rel = |a-n|/max(|a|,|n|,1e-8), pass if median < 1e-6 per tensor), full loss incl. value, entropy, KL: discrete and Gaussian policy x clip / noclip / kl. Ratios are forced off 1 (0.5-1.4) so 38-50% of samples sit outside the clip band and the clip branch is really exercised. Every tensor passes, medians 1e-11 to 6e-8 (`logs/gradcheck.json`, `figures/gradcheck_summary.png`). GAE vs a brute-force double loop with terminals and truncations: max abs diff 4e-16.

**Noise vs bug (eps sweep).** Finite-difference step from 1e-1 to 1e-12, worst per-tensor median relative error: the correct gradient gives a V (truncation error ~eps^2 on the right, float64 round-off ~1e-16/eps on the left) with a floor of 1.7e-8 near eps 1e-5. Injected bugs show a flat floor that does not move with eps: "clip mask ignored" sits at 0.94 for every eps, "entropy gradient dropped" at 0.14. Rule used: error that shrinks as eps shrinks and then rises again is finite-difference noise; error that stays flat is a bug. (Only the worst-tensor view catches the entropy bug: it touches one tensor, the log-std, so a median over all coordinates hid it in my first version.)

## Entry 3 - CartPole ablation (2026-12-24)

`run_all.sh`: CartPole-v1, MLP 64-64 tanh, 100k env steps, 3 seeds per arm, the process-level logs are `logs/cartpole-*.log` and `.json`, curves `figures/cartpole_ablation.png`, table `logs/results_table.md`. Greedy final evaluation: 50 episodes.

| arm | greedy eval per seed | mean | mean KL(old\|new) after update | max KL | mean clip fraction | first eval >= 475 (steps, per seed) |
|---|---|---|---|---|---|---|
| clip eps 0.2 | 500, 500, 500 | 500 | 0.0043 | 0.014 | 0.04 | 20k, 20k, 20k |
| adaptive KL (dtarg 0.01) | 500, 500, 500 | 500 | 0.0212 | 0.27 | 0.11 | 31k, 20k, 20k |
| no clip | 500, 402, 500 | 467 | 0.7480 | 4.6 | 0.28 | 10k, 10k, 41k |

What the numbers say, without over-reading three seeds on an easy task:
- **The paper's mechanism shows up clearly, its score gap does not.** Without clipping the policy moves about 170x further per update than with clipping (KL 0.75 vs 0.0043 after 10 epochs; max 4.6 nats), the training return swings between 170 and 500 and one seed's final policy is at 402. Clipping keeps KL near 0.004 and the return sits on 500 from step ~25k. This matches Fig. 1/2 and the Table 1 story (no-clip unstable) in direction. It does not reproduce the size of the gap: no-clip reaches 475 earliest in 2 of 3 seeds (10k steps) and ends at 500 in 2 of 3, because CartPole is too easy to make big steps fatal.
- **Adaptive KL works but is looser:** its KL after the update is 5x the clip arm's and it has more clipped ratios (0.11) and visible dips in training return, consistent with the paper ranking KL below clip. beta adapts (see `beta` in the logs).
- Not established: any ordering between clip and KL at 3 seeds with every arm at 500; no conclusion about eps 0.1/0.3 or fixed beta (Kaggle run), and nothing about MuJoCo.

## Entry 4 - Pendulum (clip, 1 seed, local sanity run)

Pendulum-v1, Gaussian policy, 400k steps, clip 0.2, hyper-parameters in deviation 3. Greedy eval -913 at 10k steps, -106 to -300 from 130k on, final 50-episode eval -218 (std 136, min -513); a random policy scores about -1200 to -1500 and a good controller about -150. One seed, noisy, not tuned; it shows the continuous path (Gaussian logp, log-std gradient, obs normalisation) learns. Curves in `figures/pendulum_ablation.png` (single arm). The three-way Pendulum ablation is queued in the notebook.

## Bugs and lessons while building

- First eps sweep did not flag the injected "entropy dropped" bug (its error looked as small as the correct gradient's) because the metric was a median over all coordinates and the bug lives in one 2-element tensor (log-std); the sweep now takes the worst tensor and flags it.
- Discrete actions were stored in a float array and crashed the indexing in the first smoke run; found by the smoke pass, not in production.
- The notebook smoke on the real envs (12 arm x env combos) caught `wandb.summary.update(**kwargs)` not existing in wandb 0.25+ (SummaryDict.update takes a dict); fixed by item assignment. The same crash would have killed every full-run job at the very end after the logs were written.
- `wandb sync --sync-all` was removed in recent wandb; the notebook falls back to `wandb sync --yes` and also zips the offline run dirs, so nothing depends on the sync succeeding.
- figures.py mask bug (indexed the seeds axis instead of iterations) was caught by running the scheduler plus plots on 6 tiny jobs before committing the notebook.

## Entry 5 - Kaggle grid (2026-12-24)

Kaggle CPU run `pfs36-ppo-cpu`, 66.6 min, exit ok. Raw logs, per-seed json and the driver summary: `logs_kaggle/`; figures: `figures_kaggle/` (`cartpole_ablation.png`, `pendulum_ablation.png`, `gradcheck_summary.png`); run log `logs_kaggle/kaggle_run.log`. Greedy eval is 50 episodes per seed. Arms: clip eps 0.1/0.2/0.3, adaptive KL, fixed-beta KL, no clip.

**Seed counts are uneven.** CartPole has 5 seeds per arm. Pendulum has 5 seeds for clip0.2, kl and noclip, but only 3 for clip0.1, clip0.3 and klfixed (the run deadline cut the rest), so those three rows are weaker evidence.

| env | arm | seeds | mean greedy eval | mean KL after update | max clipfrac |
|---|---|---|---|---|---|
| CartPole | clip 0.1 / 0.2 / 0.3 | 5 | 500 / 500 / 500 | 0.0013 / 0.0036 / 0.0087 | 0.25 / 0.19 / 0.25 |
| CartPole | adaptive KL | 5 | 500 | 0.0223 | 0.59 |
| CartPole | fixed-beta KL | 5 | 500 | 0.0028 | 0.27 |
| CartPole | no clip | 5 | 426 (500, 500, 394, 239, 500) | 1.36 | 0.77 |
| Pendulum | clip 0.1 (3 seeds) | 3 | -300 | 0.022 | 0.48 |
| Pendulum | clip 0.2 | 5 | -219 | 0.078 | 0.42 |
| Pendulum | clip 0.3 (3 seeds) | 3 | -389 | 0.573 | 0.70 |
| Pendulum | adaptive KL | 5 | -177 | 0.012 | 0.44 |
| Pendulum | fixed-beta KL (3 seeds) | 3 | -186 | 0.028 | 0.39 |
| Pendulum | no clip | 5 | -1525 | 2064 | 1.00 |

Reading it:
- The one clear result is that removing the clip hurts and destabilises: on CartPole 2 of 5 seeds fall below 500 and KL per update is 100-1000x the clipped arms; on Pendulum no clip stays at about -1500, which is a random-policy score.
- **On Pendulum the KL-penalty arms (-177, -186) beat clip 0.2 (-219).** This is the opposite of the paper's ordering (clip best, KL worse, Table 1 on MuJoCo). I did not tune the arms equally and Pendulum is not MuJoCo, so I do not claim it contradicts the paper, only that it did not reproduce here.
- Among clip values, 0.2 is best and 0.3 is worst on Pendulum, matching the paper's trend, but the 0.1 and 0.3 rows have 3 seeds with wide spread (clip0.1 ranges -534 to -169, clip0.3 -673 to -226), so the ordering is not established.
- CartPole is saturated at 500 for every arm except no clip, so it only separates "stable" from "unstable".
- wandb sync on the notebook failed (no API key on Kaggle, rc 1). The offline run dirs are in the Kaggle output but not committed.

## Entry 6 - correction after a 300 min rerun (2026-12-25)

Entry 5 said the run deadline cut the Pendulum seeds for clip0.1, clip0.3 and fixed-beta KL. That was wrong. The grid in `run_kaggle.py` defines 3 seeds for those three Pendulum arms by design (5 for every other arm). I re-ran the identical grid as `pfs36-ppo-cpu-long` with a 300 min deadline: 54 of 54 jobs finished, every json has `stop: steps`, no job hit its deadline, and `results_table.md` is identical to Entry 5 to every digit (same seeds, same numbers). The long output is not committed again for that reason; the logs in `logs_kaggle/` are the evidence.

What this changes: the 3-seed rows are a design choice, not an interrupted run, so the Entry 5 caveat about wide spread and a weak ordering still stands, but the cause was the grid, not Kaggle limits. Running 5 seeds for those arms would need a grid change and a new run.
