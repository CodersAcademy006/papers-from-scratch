# 31 — Denoising Diffusion Implicit Models

Song, Meng, Ermon 2020, arXiv:2010.02502. Numpy, MNIST. Reuses the paper-30 U-Net and its Kaggle-trained EMA weights (7,550 steps, `logs/ddpm30_ema_params.npz`); nothing is retrained here. Issue #73.

## Entry 1 — Sampler, tests, local run (2026-12-24)

**What is built** (`ddim.py`): eq. (12) with sigma_t = eta sqrt((1-abar_prev)/(1-abar_t)) sqrt(1-abar_t/abar_prev), abar_0 := 1; linear and quadratic tau sub-sequences (App. D.2); deterministic encoder (eq. 14 run toward higher noise); slerp. `run_ddim.py` runs the experiments.

**Tests** (`test_ddim.py`, `logs/test_ddim.log`, all pass): tau sub-sequences; 1-abar_prev-sigma^2 >= 0 for eta in {0,.2,.5,1} on S in {10,50,1000}; eta=1 with S=T has sigma^2 = beta_tilde and the same mean as the DDPM posterior mean and as paper 30's Algorithm 2 mean (atol 1e-10); with the true noise as eps, eta=0 recovers x0 exactly for S in {1,5,50}; eta=0 gives bitwise-identical x_0 for the same x_T and eta=1 differs across noise seeds but repeats for the same seed. The float64 gradcheck of the network is inherited from paper 30 (`30_ddpm/logs/gradcheck.log`), nothing in the network changed.
One difference worth knowing: eta=1 over a sub-sequence is not paper 30's sampler exactly. Paper 30 uses sigma^2 = beta_t; DDIM eta=1 uses the posterior variance beta_tilde. Means match, variances differ (beta_tilde < beta_t).

**Quality metrics, no FID.** A numpy MLP (784-256-10, 3 epochs on 20k train images, 94.9% test accuracy here) scores samples: mean max-probability, entropy, fraction > 0.9, and class balance (entropy of the predicted-class histogram / ln 10). Plus mean L2 distance of each sample (28x28 crop, [0,1]) to its nearest MNIST test image. Reference rows: real train digits and pure noise. All cells share the same x_T.

**Local run** (`logs/run_local.log`, `logs/results_local.json`; Mac under load average 20+, so it is small: n=16 samples per cell, S in {10,20,50}, inversion on 8 test digits, 10 min wall). Real MNIST throughout.

| eta | S | conf | entropy | conf>0.9 | class bal. | NN L2 |
|---|---|---|---|---|---|---|
| real train | - | 0.928 | 0.221 | 0.81 | 0.785 | 5.18 |
| noise | - | 0.731 | 0.733 | 0.06 | 0.298 | 16.19 |
| 0 | 10 | 0.745 | 0.783 | 0.25 | 0.837 | 5.86 |
| 0 | 20 | 0.771 | 0.718 | 0.31 | 0.837 | 6.06 |
| 0 | 50 | 0.774 | 0.704 | 0.31 | 0.837 | 6.14 |
| 0.2 | 50 | 0.706 | 0.818 | 0.25 | 0.950 | 6.11 |
| 0.5 | 50 | 0.743 | 0.722 | 0.31 | 0.851 | 6.31 |
| 1.0 | 10 | 0.676 | 0.911 | 0.19 | 0.875 | 5.54 |
| 1.0 | 50 | 0.735 | 0.715 | 0.25 | 0.814 | 6.11 |

(full grid in `logs/results_local.json`). Reading, honestly: with n=16 these numbers are noisy (one sample moves conf by ~0.06) and I do not claim an ordering between etas. What the data does support: every cell sits well below real digits on confidence (0.68-0.80 vs 0.93) and well above them on entropy, which matches the weak 7.5k-step model; and the confidence metric alone is weak, since pure noise scores 0.73, so NN distance (noise 16.2 vs samples 5.5-6.3 vs real 5.2) is what separates "digit-like" from noise. Samples at eta=0 are visibly consistent across S (`figures/samples_eta0.0_local.png`: same strokes at S=10, 20, 50); MSE of the eta=0 output to the S=50 output is 0.0103 (S=10), 0.0016 (S=20), matching the paper's claim that x_T carries the high-level content.

**Inversion** (encode 8 test digits with S steps, decode with S steps, per-dim MSE, pixels in [-1,1]): S=10 0.189, S=20 0.043, S=50 0.0055 (`figures/recon_vs_S_local.png`, `recon_S50_local.png`). Error falls roughly 4x per doubling of S, same direction as the paper's Table 2, at a much higher absolute level since this model is tiny. The encoder queries the model at timestep index 0 for the first step (abar=1); that is an approximation of mine, not from the paper.

**Interpolation** (S=50, eta=0, `figures/interp_slerp_vs_linear_local.png`, `interp_real_local.png`): slerp keeps the latent norm (32.5 at the midpoint, same as the endpoints), linear interpolation shrinks it to 23.3. Linear midpoints decode to dimmer, thinner images (mean pixel 0.048 vs 0.121). The classifier is 0.98 confident on the linear midpoints and 0.58 on slerp midpoints, which says the classifier rewards simple thin strokes, not that linear is better; I do not read it as quality. Interpolating between encoded real digits works the same way (`interp_real_local.png`).

**Not done yet.** The larger Kaggle CPU run (n=64, S up to 100, plus S=1000 for eta 0 and 1, S=1000 inversion, 110 min deadline) is built and smoke-tested locally but not launched: `tools/kaggle/queue/31_ddim/`. Its numbers will replace the small-n ones above. wandb: 30+ distinct keys logged offline (offline dir not committed, it is gitignored).
