# 49 - A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)

Chen, Kornblith, Norouzi, Hinton, ICML 2020, arXiv 2002.05709. Category J (representation learning). Issue #44.
Paper PDF is local only (gitignored). Everything is numpy with a hand-written backward; conv and BN come from `layers.py` (copied from 27_dcgan).

---

## Entry 1 - What the paper says and what I built (2026-12-24)

Pipeline (Algorithm 1): for a minibatch of N images draw two augmentations t, t' per image, giving 2N views. Encoder f gives h, projection head g gives z = g(h). For a positive pair (i, j) the NT-Xent loss is
`l(i,j) = -log( exp(sim(z_i,z_j)/tau) / sum_{k != i} exp(sim(z_i,z_k)/tau) )`, sim = cosine. Loss = mean over all 2N anchors. The other 2N-2 views in the batch are the negatives. After training g is thrown away and h is used for a linear probe.

Backward of NT-Xent, by hand (`simclr.ntxent`). With `P` the row softmax over the logits `C/tau` (diagonal masked out), `y` the positive index of each row:
`dS = (P - onehot(y)) / 2N`, `dzn = (dS + dS^T) zn / tau`, then through the l2 normalisation `dz = (dzn - zn (zn . dzn)) / ||z||`.
The `dS^T` term is the one that is easy to forget: z_i appears both as an anchor (row i) and as a candidate in every other row's softmax (column i). The negative control below drops it and the check catches it.

What I built (`simclr.py`):
- Encoder f: conv3x3(s1)-BN-ReLU, then three conv3x3(s2)-BN-ReLU, widths 32/64/128/128, global average pool, h is 128-d. Plain, no residuals (the paper uses ResNet-50; CIFAR stem there is also 3x3 stride 1, Appendix B.9). 0.4 s per step at batch 128 (256 views) on the Mac.
- Head g: Linear(128,128)-ReLU-Linear(128,64) as in the paper's 2-layer MLP, or identity (`nohead`, loss applied directly to h).
- Augmentations, all numpy and batched (`crop_resize_flip`, `color_distort`): random resized crop (area 0.2-1, the paper's 0.08 is too aggressive for 32 px), bilinear resize back to 32x32, flip p 0.5; colour jitter (brightness, contrast, saturation 0.8s, hue 0.2s, s = 0.5 as Appendix B.9) with p 0.8, grayscale p 0.2. No Gaussian blur (the paper also drops it for CIFAR).
- Optimiser: Adam lr 1e-3, 20 warmup steps, cosine decay, wd 1e-6, batch 128. The paper uses LARS because of batch 4096; at 128 Adam is the plain choice.
- Linear probe: frozen encoder, BN running stats re-estimated from 8 clean batches (the stats learned on augmented views are wrong for clean test images), features standardised, multinomial logistic regression, full-batch Adam 300 steps, L2 1e-4.
- Data: CIFAR-10 from the official cs.toronto.edu tarball, downloaded inside `load_cifar`. 50000 train images (labels never used in pretraining), 10000 test.

Deviations from the paper: much smaller encoder, 150 steps (0.4 epoch) instead of 100-1000 epochs, batch 128 instead of 256-4096, Adam, jitter applied in a fixed order (paper randomises it), crop area lower bound 0.2, linear probe on the first 5000 train / first 5000 test images in the local run. Absolute accuracies are therefore nowhere near the paper's 94 percent. What can be compared is direction: random-init vs trained, and the three ablations.

## Entry 2 - Gradcheck (float64, real CIFAR-10) (2026-12-24)

`test_gradcheck.py`, log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`. Real CIFAR images, two augmented views, cropped to 16x16 and a tiny encoder (4/6/6) so float64 central differences are cheap. Every entry takes the best relative error over eps in {1e-4, 1e-5, 1e-6} (a ReLU kink can straddle one eps; a real bug stays wrong at all three).

| check | entries | max rel err |
|---|---|---|
| NT-Xent alone, tau 0.5 | 70 | 3.1e-9 |
| NT-Xent alone, tau 0.1 | 70 | 1.4e-8 |
| encoder + MLP head, tau 0.5 (13 tensors: conv W, BN gamma/beta, linear W/b) | 73 | 1.4e-9 |
| encoder + MLP head, tau 0.1 | 73 | 1.8e-9 |
| encoder, no head, tau 0.5 | 50 | 5.6e-8 |

### eps sweep and negative controls
Median relative error on 12 entries of the first conv weight, eps from 1e-1 to 1e-10:

| eps | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 |
|---|---|---|---|---|---|---|---|---|---|---|
| real backward | 1.3e-1 | 1.5e-2 | 6.0e-4 | 6.0e-8 | 3.2e-10 | 1.3e-10 | 1.9e-9 | 2.6e-8 | 1.9e-7 | 2.0e-6 |
| no transpose term (`dS` only) | 1.4e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 | 2.6e-1 |
| no 1/norm in l2 Jacobian | 7.3e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 | 7.7e-1 |
| BN backward without mean terms | 5.3e-1 | 4.5e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 | 4.3e-1 |

The real backward is a V: error falls as eps shrinks down to about 1e-6, then float64 rounding takes over and it rises again. Each broken backward goes flat at a large value and never shrinks. The script exits 1 if a control is not detected.

What went wrong on the way:
1. First sweep returned nan for every eps. Cause: the tiny net with all biases 0 and gamma 1 has a head row that is dead after ReLU, so `||z|| = 0` for two of the eight views and the normalisation divides by zero. Fix: add small random offsets to every 1-D parameter (BN gamma/beta, linear bias) in `make_model`. This also makes the check touch gamma/beta/b with realistic values.
2. numpy on macOS (Accelerate) raises spurious "divide by zero / overflow in matmul" RuntimeWarnings on finite data. The training loop asserts the loss is finite and the warning class is filtered, so a real NaN still fails.

## Entry 3 - Local real run: pretrain 150 steps, linear probe (2026-12-24)

`run_experiments.py --tag local --steps 150 --probe-train 5000 --probe-test 5000 --probe-every 75`, CIFAR-10, batch 128, seed 0, one run per config. Logs `logs/local_<config>_s0.json` (full per-step history), `logs/local_summary.md`, `logs/local_results.json`, figures `figures/local_curves.png`, `local_ablations.png`, `local_probe_progress.png`. wandb project papers-from-scratch, group 49_simclr, offline (`wandb/` is gitignored).

Linear probe, test accuracy on the first 5000 CIFAR-10 test images (probe trained on the first 5000 train images, 10 classes, chance 10 percent):

| config | head | tau | aug | steps | probe on h | probe on z |
|---|---|---|---|---|---|---|
| random-init encoder | - | - | - | 0 | 0.3500 | - |
| base | MLP | 0.5 | crop+colour | 150 | **0.4254** | 0.3958 |
| tau0.1 | MLP | 0.1 | crop+colour | 150 | 0.4150 | 0.4098 |
| tau1.0 | MLP | 1.0 | crop+colour | 150 | 0.4162 | 0.3792 |
| nohead | none (loss on h) | 0.5 | crop+colour | 150 | 0.4024 | - |
| aug_crop | MLP | 0.5 | crop+flip only | 150 | 0.3890 | 0.3304 |
| aug_color | MLP | 0.5 | colour only | 150 | 0.3798 | 0.3478 |

Reading, with the caveat that this is one seed and 0.4 epoch of training, and the binomial standard error of a 5000-image accuracy near 0.4 is 0.7 points (training noise is not measured yet; the Kaggle run has 2 seeds):
- Pretraining works: +7.5 points over the random-init encoder with BN re-estimated the same way (35.0 to 42.5). This is the only gap I would call clear.
- Augmentation composition matches Fig 5 in direction: crop+colour 42.5 > crop only 38.9 > colour only 38.0. The contrastive top-1 (find the positive among 255 candidates) explains why: colour only reaches 1.00, crop only 0.74, crop+colour 0.19 (`local_curves.png`). The task is solved by matching colour histograms, which is a shortcut, and the representation it forces is worse. This is the paper's point that "the model can almost perfectly identify the positive pairs" with a single transformation.
- Head: no head 40.2 vs MLP head 42.5 on h, +2.3 points. Direction as in Sec 4.2 (paper: >10 points on ImageNet with 100x the training), size not trustworthy at one seed.
- h vs z: probe on h beats probe on z for base (42.5 vs 39.6), tau1.0 (41.6 vs 37.9), aug_crop (38.9 vs 33.0), and is flat for tau0.1 (41.5 vs 41.0). Mostly the paper's "layer before the head is better" claim; one exception, and it is the config with the lowest tau, where z is least invariant.
- Temperature: 0.5 best (42.5), 0.1 and 1.0 both about 41.5. Same optimum as Appendix B.9, but the 1-point gaps are inside the noise I expect and I am not claiming it.

Things that went wrong in the run itself:
1. The first launch was killed from outside after 4 of 7 configs (another process on the shared Mac). I re-ran the missing configs; the re-run of aug_crop printed the same losses to 3 decimals as the killed one, so the seed is deterministic. The partial log is `logs/local_run_part1.log`, the rest `local_run_part2.log`.
2. The per-config time cap (machine was loaded, 0.5-0.7 s/step) cut `nohead`, `tau0.1`, `tau1.0` to 117 / 128 / 144 steps. Compared at unequal steps is unfair, so those three were re-run for the full 150 and the capped files were moved to the Trash. Every number above is 150 steps. `steps_done` is stored in every json so a capped run can never pass as a full one.
3. On this Mac `urllib` failed with CERTIFICATE_VERIFY_FAILED (python.org build has no CA bundle). `load_cifar` now uses certifi when it is installed. Found only because I ran the Kaggle notebook's embedded copy in a fresh directory without cached data.

wandb keys per run, 28 distinct (19 logged every step, 7 probe/time scalars, 2 histograms): loss, loss_ema, pos_sim, neg_sim, sim_gap, contrastive_top1, lr, grad_norm, param_norm, step_time, aug_time, fwd_time, bwd_time, opt_time, imgs_per_sec, rss_gb, h_std, z_std, epoch, probe_mid_acc_h, probe_mid_acc_z, probe_acc_h, probe_acc_z, probe_train_acc_h, probe_h_feat_std, train_time_min, pos_sim_hist, neg_sim_hist.

## Open

- Kaggle CPU run (queued, not launched): 1200 steps x 7 configs x 2 seeds, full 10000/10000 probe. Will give seed spread and tell whether the 1-2 point effects (head, temperature) are real.
- Nothing here reaches the paper's regime (ResNet-50, 100+ epochs, batch 4096). Claim is limited to the direction of the ablations on a small encoder.

## Entry 5 - Kaggle ablation run (2026-12-24)

Kaggle CPU `pfs49-simclr-cpu`, 168.8 min. CIFAR-10, 2 seeds per config (100, 101), linear probe on frozen h (and on z for the projection-head configs). Raw per-run json, summary table and run log in `logs_kaggle/`, figure `figures_kaggle/kaggle_ablations.png`.

**Deviation first: pretraining was heavily cut.** The command asked for 1200 steps per config; the 166 min deadline stopped every run at roughly 400-460 optimizer steps. Absolute accuracies are therefore low and the run is a short-budget comparison, not a SimCLR reproduction. The step counts also differ between configs (406 to 457), because the cut was by wall time.

| config | head | tau | aug | steps | probe on h (mean +- std, 2 seeds) | probe on z |
|---|---|---|---|---|---|---|
| random-init encoder | none | - | - | 0 | 0.3650 +- 0.0075 | - |
| base | mlp | 0.5 | crop+color | 406 | 0.4772 +- 0.0060 | 0.4453 |
| tau 0.1 | mlp | 0.1 | crop+color | 409 | 0.4961 +- 0.0071 | 0.4800 |
| tau 1.0 | mlp | 1.0 | crop+color | 409 | 0.4728 +- 0.0013 | 0.4314 |
| no head | none | 0.5 | crop+color | 415 | 0.4517 +- 0.0019 | - |
| crop only | mlp | 0.5 | crop | 442 | 0.4194 +- 0.0008 | 0.3530 |
| color only | mlp | 0.5 | color | 457 | 0.3663 +- 0.0010 | 0.3043 |

What holds up (differences much larger than the seed spread, same data, same short budget):
- Pretraining beats a random encoder: 0.477 vs 0.365 on the probe (base).
- **Composition of augmentations matters most, as in the paper (Fig. 5):** crop + color 0.477 > crop only 0.419 > color only 0.366, and color-only is no better than the random encoder (0.3663 vs 0.3650).
- Probing h beats probing z for every projection-head config (0.477 vs 0.445 base), the paper's point that the head throws information away. The head also helps h: with head 0.477, without 0.452.

What is weaker:
- Temperature: tau 0.1 (0.496) > 0.5 (0.477) > 1.0 (0.473). The ordering matches the paper but the 0.5 vs 1.0 gap (0.004) is inside noise at 2 seeds, and steps differ by 3 between rows.
- Only 2 seeds; no confidence intervals. wandb sync failed on Kaggle (no key).

## Entry 6 - Kaggle long rerun (2026-12-25)

Kaggle CPU `pfs49-simclr-cpu-long`: same code, args and seeds (100, 101) as entry 5, deadline 600 min. Files: `logs_kaggle_long/` (per-run json, `kaggle_results.json`, `kaggle_summary.md`, gradcheck log and json), `figures_kaggle_long/` (the notebook's kaggle_* figures).

**Deviations first.**
- No deadline cut: all 12 trained runs (6 configs x 2 seeds) have steps_done 1200 = steps_planned 1200; the two random-init rows have 0 steps by design. Per-run time 35.9 to 39.0 min, 455.8 min summed over the 14 runs. I do not have the notebook's total wall time or its run log (not in the pulled output), so I cannot say how many runs ran at once; the sum is just the per-run minutes added up.
- wandb: no key, offline dirs not committed.
- Gradcheck was not re-run; the log in `logs_kaggle_long/` is the one the notebook produced (ALL PASS, negative controls detected).

Linear probe test accuracy on h (mean over 2 seeds; probe on z in brackets), against entry 5 (about 400-460 steps):

| config | steps | long run | entry 5 |
|---|---|---|---|
| random-init encoder | 0 | 0.3650 | 0.3650 |
| base (mlp head, tau 0.5, crop+color) | 1200 | 0.4998 [0.4682] | 0.4772 [0.4453] |
| tau 0.1 | 1200 | 0.5262 [0.5074] | 0.4961 [0.4800] |
| tau 1.0 | 1200 | 0.4958 [0.4535] | 0.4728 [0.4314] |
| no head | 1200 | 0.4596 | 0.4517 |
| crop only | 1200 | 0.4205 [0.3590] | 0.4194 [0.3530] |
| color only | 1200 | 0.3629 [0.3015] | 0.3663 [0.3043] |

Per-seed h accuracy, long run: base 0.4944 / 0.5051, tau 0.1 0.5272 / 0.5251, tau 1.0 0.4927 / 0.4988, no head 0.4651 / 0.4541, crop only 0.4198 / 0.4213, color only 0.3637 / 0.3622, random 0.3725 / 0.3576.

**Was the earlier "cut by deadline" claim right?** Yes. Entry 5 said the deadline stopped runs at 406 to 457 steps (means of the two seeds; per-run 370 to 511). The per-step time matches: base seed 100 took 12.3 min for 370 steps then (about 2.0 s/step) and 39.0 min for 1200 steps now (about 1.95 s/step). The runs are the same speed, they just had budget to finish. The gain from the extra steps is +0.02 to +0.03 on h for the head configs (base +0.023, tau 0.1 +0.030, tau 1.0 +0.023), +0.008 for no head, about 0 for crop only and color only.

What holds up with the full 1200 steps (differences larger than the seed spread):
- Pretraining beats random init: 0.4998 vs 0.3650 on base.
- Augmentation composition: crop+color 0.4998 > crop only 0.4205 > color only 0.3629. Color only is no better than the random encoder (0.3629 vs 0.3650, and the random seeds themselves span 0.3576 to 0.3725), same as entry 5.
- Probing h beats probing z in every head config (base 0.4998 vs 0.4682, tau 0.1 0.5262 vs 0.5074, tau 1.0 0.4958 vs 0.4535). The head also helps h: 0.4998 with, 0.4596 without (+0.040, seeds do not overlap: 0.4944/0.5051 vs 0.4651/0.4541). Entry 5 had the same direction with a +0.025 gap.
- Temperature: tau 0.1 (0.5262) is above 0.5 (0.4998) with non-overlapping seeds. The gap between tau 0.5 and tau 1.0 is 0.004 and the per-seed ranges overlap (0.4944-0.5051 vs 0.4927-0.4988), so that ordering is not established. Same as entry 5.

**Not established:** only 2 seeds and no confidence intervals; 1200 steps at batch 128 is far below the paper's schedule (hundreds of epochs, batch up to 8192), so this is still a short-budget ablation and absolute accuracies (about 0.50) are far below any paper number; the tau 0.1 win may change with a longer schedule.
