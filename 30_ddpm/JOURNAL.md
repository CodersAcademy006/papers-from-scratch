# 30 — Denoising Diffusion Probabilistic Models

Ho, Jain, Abbeel 2020, arXiv:2006.11239. Numpy, manual backward, MNIST.

## Entry 1 — Build, gradcheck, Kaggle CPU run (2026-12-24)

Model: small time-conditioned U-Net (ResBlocks with GroupNorm + SiLU, sinusoidal time embedding through an MLP, skip concat, nearest upsample), ch 32. Differences from the paper, up front: no self-attention and no dropout, 32x32 MNIST instead of CIFAR-10, tiny width. Loss is L_simple (eps prediction), linear beta 1e-4 to 0.02, T=1000, Adam lr 2e-4, EMA 0.999, ancestral sampler with sigma^2 = beta.

Gradcheck (float64, ch16): every tensor passes, medians around 1e-11 to 1e-8, `logs/gradcheck.log`.

Kaggle CPU run (`pfs30-ddpm-mnist-cpu`, official account): 10 h deadline, it reached **7,550 steps** (about 0.22 steps/s on Kaggle CPU) against the paper's 800k. Training loss fell from 0.36 (step 50) to 0.0195 (step 7550). Raw per-50-step log: `logs/train_kaggle.json`; figures: `figures/training_loss_kaggle.png`, `forward_process_kaggle.png`, `samples_ema_kaggle.png`.

Samples (EMA weights, 16 images): stroke-like blobs with some digit-like shapes (a 4, 6, 2 are plausible) but most are not clean digits. That is what 1% of a small model's budget gives; I make no quality claim and report no FID. The wandb sync step failed on Kaggle (rc 1), so the offline run was not uploaded; the committed json is the source of truth.
