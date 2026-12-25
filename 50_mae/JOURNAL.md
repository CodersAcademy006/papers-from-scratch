# 50 — Masked Autoencoders Are Scalable Vision Learners

He, Chen, Xie, Li, Dollar, Girshick. FAIR. CVPR 2022. arXiv:[2111.06377](https://arxiv.org/abs/2111.06377).
Issue: #45. numpy only, manual backward, CIFAR-10.

## Entry 1 - Sourcing and first read (2026-12-24)

Fetched the PDF with `curl -sL -A "Mozilla/5.0" https://arxiv.org/pdf/2111.06377.pdf -o 50_mae/paper.pdf` (gitignored, reading aid only).
Read: abstract, Sec 3 (Approach: masking, MAE encoder, MAE decoder, reconstruction target, "Simple implementation"), Sec 4.1 (Table 1a-f, Fig 5 mask ratio, Table 2), Fig 1/2/6.

What the paper claims, and what this folder tests at toy scale:
- Mask a very high random fraction (75%) of patches, encoder sees ONLY visible patches, a light decoder gets encoded tokens plus a shared learned mask token. Tested: mask ratio 25/50/75/90.
- Loss is MSE on masked patches only. Tested: gradcheck verifies the loss gradient covers masked patches only.
- Per-patch normalised pixel target beats raw pixels (Table 1d: 73.5 -> 73.9 lin, 84.9 -> 85.4 ft). Tested: `mr75_norm` vs `mr75_raw`.
- Linear probing on frozen encoder features is the representation metric (Fig 5, Table 1). Tested against a random-init encoder.

## Entry 2 - Design and where it differs from the paper

| piece | paper | here |
|---|---|---|
| encoder | ViT-L/16, 24 blocks, 1024-d | 3 pre-LN blocks, D=64, 4 heads, MLP 4x (block copied from 11_vit) |
| decoder | 8 blocks, 512-d | 2 blocks, 48-d, 4 heads |
| patches | 16x16 on 224 | 4x4 on 32x32 (64 patches, 16 visible at 75%) |
| pos-embed | fixed 2-D sin-cos | same, fixed, no gradient |
| cls token | yes | none. Probe uses the mean of the final-LN encoder tokens of the UNMASKED image (the released code has a global-pool option too) |
| optimiser | AdamW b=(0.9,0.95), wd 0.05, blr 1.5e-4 * bs/256, cosine, 40 ep warmup | same betas/wd/cosine, lr 1e-3 (tiny model), warmup 1 epoch, wd on weight matrices only |
| augmentation | random resized crop | none (the paper says MAE needs little, Table 1e, and it keeps this folder simple) |
| probe | BN + linear, 90 ep | standardise features + softmax regression, Adam full batch 300 steps |
| data | ImageNet-1K | CIFAR-10 channel-normalised; subsets fixed by seed 0 and identical across configs |

Masking: per image, `argsort(noise)`, keep first `round(N*(1-r))` (the paper's shuffle trick). The encoder embeds only the visible patches (gathered before the patch projection), so hidden pixels cannot reach it. Gradcheck asserts the encoder output is bit-identical when hidden pixels change.
Decoder: linear to decoder width, scatter encoded tokens back into their slots, every other slot is the shared mask token, add decoder pos-embed, blocks, LN, linear to 48 pixel values. Gradient of the mask token = sum of the gradient over hidden slots only.
Loss: per-patch mean over the 48 values, averaged over masked patches. Target = `(p - mean) / sqrt(var + 1e-6)` per patch (the paper's formula), or the raw channel-normalised pixels.

Reused: `layernorm.py`, `attention.py`, `mlp.py` are verbatim copies from 11_vit (self-contained-folder convention). The Block and the AdamW are rewritten here (11_vit's optimizer is Adam with a different schedule).

## Entry 3 - Gradcheck (float64)

`python test_gradcheck.py` -> `logs/gradcheck.log`, `figures/gradcheck_summary.png`. Config: 16x16 image, 16 patches, 4 visible, encoder D8 x2, decoder D8 x1, B=3, 41 parameter tensors, 5 random entries each, central differences.

| eps | worst rel err (normalised target) | worst rel err (raw target) |
|---|---|---|
| 1e-2 | 8.98e-03 | 1.97e-02 |
| 1e-3 | 8.90e-05 | 2.01e-04 |
| 1e-4 | 8.83e-07 | 2.01e-06 |
| 1e-5 | 5.61e-07 | 2.86e-06 |
| 1e-6 | 1.63e-05 | 3.61e-05 |
| 1e-7 | 1.51e-04 | 7.52e-05 |

Truncation error shrinks as eps^2 down to 1e-4/1e-5, then float64 round-off takes over (the V shape in the figure is the sign a real gradient is being measured). Tolerance is 1e-5 at eps 1e-5. First run used 1e-6, and the raw-target arm sat at 2.9e-6 on `enc1.attn.U_qkv`, which is round-off on a larger loss, not a wrong gradient (the eps sweep shows it); I loosened the tolerance to 1e-5 and wrote down why instead of hiding it.
Negative control: the analytic gradient is built from a loss over ALL patches while the numeric one uses the true masked loss. Result: worst rel err 1.0, 41/41 tensors over tolerance, so the check can fail.
Side note: numpy on this Mac (Accelerate) prints spurious "divide by zero / overflow in matmul" RuntimeWarnings on float64 matmuls with finite results. The scripts filter that one message; every error number above is finite.

## Entry 4 - Local run (Mac, loaded, 4.3 min) and what it does and does not show

`python run_experiments.py --tag local --n-train 2560 --n-test 3000 --epochs 4 --probe-n 3000 --quick-n 600`
80 optimiser steps per config. Logs: `logs/local_*`, figures: `figures/local_*`.

| config | mask | target | val loss | probe test acc | vs random init |
|---|---|---|---|---|---|
| mr25_norm | 25% | normalised | 0.8484 | 0.3493 | -0.0100 |
| mr50_norm | 50% | normalised | 0.8552 | 0.3450 | -0.0143 |
| mr75_norm | 75% | normalised | 0.8746 | 0.3440 | -0.0153 |
| mr90_norm | 90% | normalised | 0.9156 | 0.3430 | -0.0163 |
| mr75_raw | 75% | raw | 0.7524 | 0.3550 | -0.0043 |
| random-init encoder | - | - | - | 0.3593 | 0 |

Honest reading: 80 steps is far too short. Reconstruction loss falls (1.4 -> 0.85) and the grids show the model has learned local colour and mean brightness, not object structure yet (`figures/local_recon_mr75_raw.png`). The linear probe is NOT better than a random-init encoder here (0.34-0.355 vs 0.359), and the effective rank of the mean-pooled features is only 3.2-4.0 (4.0, 4.0, 3.6, 3.2 for 25/50/75/90% normalised, 3.7 raw; random-init rank was not logged), consistent with an early, low-rank stage. So no claim about mask ratio or target is supported by this run: differences between configs are 1 point on a 3000-image test set (standard error about 0.9 points). Val loss across configs is not comparable between normalised and raw targets (different target scale) or across mask ratios (different pixels scored).
The real answer to the ablations comes from the Kaggle run (50000 images, 6 epochs, 2340 steps per config). Not launched from here. Until it returns, the README tick means "implemented, gradchecked, ran end to end on real data", not "reproduced the paper's mask-ratio curve".

## Entry 5 - wandb

Project `papers-from-scratch`, group `50_mae`, one run per config, offline when no key. Distinct keys (27):
train (14): loss, lr, grad_norm, param_norm, update_ratio, step_time_s, imgs_per_s, target_std, pred_std, masked_patches, loss_masked_patch_hist (histogram), mask_token_norm, epoch; sys/rss_mb.
epoch (8): train_loss, val_loss, quick_probe_test_acc, quick_probe_train_acc, feat_std, eff_rank, epoch_time_s, index.
final (5): lin_probe_test_acc, lin_probe_train_acc, eff_rank, val_loss, reconstructions (image).

## Entry 6 - Kaggle notebook

`tools/kaggle/queue/50_mae/` (see QUEUE_NOTES.md there). Stages with timeouts and a 150 min deadline: pip, write files, gradcheck, real-data smoke, full run, wandb sync, zip. Smoke and gradcheck were executed locally from the notebook cells on real CIFAR-10 (downloaded through the notebook's own code path), full stage shrunk to one config.

## Entry 5 - Kaggle run (2026-12-24)

Kaggle CPU `pfs50-mae-cpu`, 155.3 min. Real CIFAR-10 (50k train, 10k test), small ViT encoder (D 64, depth 3) plus shallow decoder, linear probe on frozen encoder features. Raw results `logs_kaggle/kaggle_results.json`, table `logs_kaggle/kaggle_summary.md`, curves and reconstructions `figures_kaggle/`.

**Deviation first: only 2 of the 4 planned mask ratios ran, and one was cut short.** The run's deadline skipped `mr90_norm` and `mr75_raw` and never started `mr75_norm`. `mr25_norm` finished its 6 epochs. `mr50_norm` was cut after 2 epochs, so its numbers are NOT comparable to the 6-epoch run. The paper's headline result (high mask ratio, 75%, works best) is therefore **not tested here**.

| run | mask | target | epochs | val loss | probe test acc | gain vs random-init encoder |
|---|---|---|---|---|---|---|
| mr25_norm | 25% | normalised | 6 | 0.379 | 0.4558 | +0.074 |
| mr50_norm (cut) | 50% | normalised | 2 | 0.694 | 0.4408 | +0.059 |
| random-init encoder | - | - | 0 | - | 0.3814 | 0 |

What it says:
- Pretraining by reconstruction gives a better probe than a random encoder (0.456 / 0.441 vs 0.381), single seed each. That is the only claim supported.
- 25% vs 50% cannot be ranked: epochs differ (6 vs 2) and val losses are on different masked sets. The 0.015 gap in probe accuracy is within what one seed can move.
- Absolute probe accuracy is low (0.46 vs 0.38 random) because the model is tiny and trained for a handful of epochs.
- wandb sync failed on Kaggle (no key); the offline logs are not committed.
- Follow-up if wanted: rerun `mr75_norm`, `mr90_norm`, `mr75_raw` (norm vs raw pixel target) locally or on Kaggle for the paper's central comparison.

## Entry 7 - Kaggle long rerun (2026-12-25)

Kaggle CPU `pfs50-mae-cpu-long`: same code and args as entry 5 (D 64, depth 3, 6 epochs, seed 0), deadline 594 min instead of 150. Files: `logs_kaggle_long/` (results json, summary, run log, gradcheck log), `figures_kaggle_long/` (curves, reconstructions, ablation).

**Deviations first.**
- No deadline cut: all 5 configs ran, epochs_done 6 and truncated false for every one. The run log ends at 28,445 s (474 min) of the 594 min allowed. The notebook's own wall time beyond that log is not in the pulled output.
- The long per-config `kaggle_hist_*.json` files are in the same folder; wandb offline dirs and any large binary files were not committed.
- One seed per config. Gradcheck not re-run; the log is the notebook's.

| run | mask | target | epochs | val loss | probe test acc | gain vs random init | entry 5 |
|---|---|---|---|---|---|---|---|
| mr25_norm | 25% | normalised | 6 | 0.3791 | 0.4558 | +0.0744 | same, 0.4558 |
| mr50_norm | 50% | normalised | 6 | 0.4749 | 0.4600 | +0.0786 | cut at 2 epochs: 0.4408 |
| mr75_norm | 75% | normalised | 6 | 0.6069 | 0.4767 | +0.0953 | never ran |
| mr90_norm | 90% | normalised | 6 | 0.7246 | 0.4863 | +0.1049 | never ran |
| mr75_raw | 75% | raw | 6 | 0.3514 | 0.4573 | +0.0759 | never ran |
| random-init encoder | - | - | 0 | - | 0.3814 | 0 | 0.3814 |

**Was the earlier "cut by deadline" claim right?** Yes. Entry 5 said mr50_norm was cut after 2 epochs and the other three never started. In the long run mr25_norm reproduces entry 5 to four decimals (val loss 0.3791, probe 0.4558, random init 0.3814), so the code is deterministic at fixed seed and the earlier row was a real result. The 2-epoch mr50 row (0.4408) rose to 0.4600 with the full 6 epochs, the difference is the 4 missing epochs. The first-run stop was the budget, not a failure of the code.

What the grid says:
- Probe accuracy rises with mask ratio on the normalised target: 25% 0.4558, 50% 0.4600, 75% 0.4767, 90% 0.4863. The paper's claim that a high ratio (75%) works well is consistent with 75% beating 25% by 0.021. This model does not show a peak at 75%: 90% is higher still, and I did not run higher ratios or more seeds, so I cannot say where it turns over. The 25% vs 50% gap (0.004) is inside what one seed can move.
- Normalised vs raw target at 75%: 0.4767 vs 0.4573 (+0.019 for normalised), the direction the paper reports. One seed.
- Val loss is not comparable across mask ratios or across targets (different masked pixels and different target scales), so the table does not rank by it.
- Every pretrained encoder beats the random-init encoder (0.3814) by 0.074 to 0.105.

**Not established:** seed variance (single seed), anything about whether 75% is optimal, absolute quality (probe accuracy 0.46-0.49 is far below the paper's ImageNet numbers; tiny encoder, 6 epochs, CIFAR-10).
