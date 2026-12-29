# Audit: papers 31-40 (read-only, repo at scratchpad/wt)

Grade tally: REPRODUCED 2 (33, 40), PARTIAL 7 (31, 32, 35, 36, 37, 38, 39), FAILED 1 (34).

Run hours are estimates, not measurements. CuPy ports are not written yet; port time is not included.

| # | Paper | Grade | Headline matches committed log | Main code gaps | Smallest run that raises grade |
|---|---|---|---|---|---|
| 31 | DDIM | PARTIAL: inversion, consistency, interpolation shown; central claim (better quality at few steps) not shown | yes: `31_ddim/logs/results_local_full.json` (recon MSE, mse_to_ref_S, conf) | no sigma-hat DDPM baseline (paper's main comparison), no FID or FID-style Frechet; DDPM has only 7.5k steps | retrain paper-30 DDPM about 50k+ steps, rerun eta x S grid with n>=2000 and classifier-feature Frechet, add sigma-hat. T4 + CuPy, ~3 h |
| 32 | Latent Diffusion | PARTIAL: 15.6x cost saving shown; quality only early training (pixel 800 steps vs latent 3200) | yes: `32_latent_diffusion/logs_kaggle/results_table.md`, `diff_pixel.json`, `diff_latent.json`, `ae_summary_main.json` | no cross-attention/conditioning (paper's main feature), no perceptual or GAN loss, no f sweep, no FID; AE cut at 900/1500 steps | finish AE, train both arms to plateau (~20k+ steps), n>=2000, plus class conditioning via cross-attention. T4 + CuPy, ~3-4 h |
| 33 | Neural Style Transfer | REPRODUCED (qualitative, 224 px, seed 0, one content image, two styles) | yes: `33_.../logs_kaggle/full_results_table.md` | VGG weights not mean-normalised, no strong-Wolfe, ~512 px not reached | not needed. To tighten: equal 300 evals for style-depth runs, normalised weights, 512 px. T4 ~1.5 h |
| 34 | DQN | FAILED on the central claim (learning Atari from pixels). CartPole replay ablation is real but a different setting | yes: `34_dqn/logs/cartpole-*.json` (recomputed 271.9 vs 79.2; evals match). Note `logs/results_table.md` shows different "final eval" values (5-episode eval); report discloses | none in the algorithm (Atari CNN and preprocessing built), never trained | Pong on T4 + CuPy, ~2M agent steps, env on CPU: ~8 h, one session; learning not guaranteed without a target net |
| 35 | A3C | PARTIAL: CartPole learns, 2.3x speedup at 4 workers, no edge over batched A2C; Acrobot unsolved | yes: `35_a3c/logs_kaggle/results_table.md` | no async 1-step Q, n-step Q, Sarsa; no conv/LSTM net; no continuous control; loss is mean not sum | Pong A3C on Kaggle CPU (4 vCPU), 1/2/4 workers: ~10-12 h, risky in NumPy. Paper's 57-game table, TORCS: INFEASIBLE (compute, 16 cores per game over days) |
| 36 | PPO | PARTIAL: clip vs no-clip clear; on Pendulum adaptive KL beats clip (opposite to paper); CartPole saturated | yes: `36_ppo/logs_kaggle/results_table.md` | only one dtarg and one fixed beta; no entropy/shared-net Atari variant; no MuJoCo | gymnasium[mujoco] 4 tasks x 6 arms x 3 seeds x 1M steps, NumPy. Kaggle CPU, ~3 h. Best value upgrade |
| 37 | AlphaZero | PARTIAL: beats random and 100-rollout UCT, loses to depth-4 alpha-beta; value loss does not fall | yes: `37_alphazero/logs_kaggle/kaggle_summary.md` | Connect-4 only, no tree reuse, Adam not SGD schedule, toy scale (400 games) | ~200 iters x 100 games, 100-200 sims, 2 seeds, batched leaf eval; goal is beating depth-4. Kaggle CPU, ~8-11 h. Chess/shogi at paper scale: INFEASIBLE (5000 TPUs) |
| 38 | Double DQN | PARTIAL: CartPole bias gap p=0.043, fails multiple-testing; Acrobot none; no score gain | yes: `38_double_dqn/logs_kaggle/results_table.md` | synthetic Fig 1/2 overestimation experiment skipped; no Atari; no tuned Double DQN | implement synthetic Fig 1/2 (minutes) plus pre-registered CartPole test, 20-30 seeds, more probe states. Kaggle CPU, ~1-2 h |
| 39 | GAE | PARTIAL: estimator bias/variance trade-off shown; interior-lambda optimum not seen in returns | yes: local `39_gae/logs/local_cartpole_*.json` (recomputed), Kaggle 114 complete runs confirmed. `logs_kaggle/kaggle_tables_recomputed.md` is wrong in places (report says so); journal not corrected | no TRPO, no trust-region value fit, no 3D locomotion, no Gaussian head; advantage standardisation always on | TRPO (CG + FVP by hand) on the paper's cart-pole setting, standardisation off, 20 seeds. Kaggle CPU ~3 h (plus code). 3D biped/quadruped at paper scale: very costly, likely INFEASIBLE in NumPy |
| 40 | NTM | REPRODUCED for copy and associative recall (one seed); repeat copy not reproduced | yes: `40_.../logs_kaggle/kaggle_{copy,assoc,repeat}_table.md` | no priority sort, no dynamic n-grams; LSTM baseline 1 layer (paper 3); Adam not RMSProp | 5 seeds copy + assoc, 3-layer LSTM with more iterations. Kaggle CPU ~6-8 h (T4 gives little at this size) |

## Notes (skeptical)

- 33: graded REPRODUCED because the paper's claim is visual. The committed result image has heavy high-frequency noise; no numeric metric, one image.
- 40: weakest REPRODUCED. n=1; the LSTM baselines did not fit even the training range, so "NTM generalises better than LSTM" partly measures optimisation. The two NTM controllers swap wins between tasks. A strict reader would say PARTIAL until seeds are run.
- 39: journal Kaggle table mixes truncated runs; report.tex is the correct source.
- 36: journal Entry 6 (300 min rerun) has no committed evidence.
- 38: journal entry numbering has two "Entry 4".
- 31: confidence metric cannot tell samples from noise (0.67-0.77 vs 0.68 noise); quality grid carries no information.
- 34: "FAILED" is about the paper claim, not code quality; code and gradcheck look complete. PARTIAL only if CartPole is accepted as a stand-in.
- Headline checks: tables compared against committed summary logs; 31, 34, 39 partly recomputed from raw json. Not every number in every report was checked. Code gaps come from reports, journals and file skims, not a line-by-line code review. Nothing was trained or run beyond JSON reading.
- Worktree has untracked `14_lstm/fast*.py` and `tools/kaggle/queue/14_lstm_fast/` (outside this range, not touched by me).
