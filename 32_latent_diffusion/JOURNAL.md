# 32 - High-Resolution Image Synthesis with Latent Diffusion Models

Rombach, Blattmann, Lorenz, Esser, Ommer 2021, arXiv:2112.10752. Numpy, manual backward, real MNIST.

## Entry 1 - Setup, deviations, gradcheck (2026-12-24)

Deviations from the paper, first:
- Scale: MNIST padded to 32x32 (1 channel), not 256x256 / 512x512 natural images. A 414k-parameter U-Net, not a ~400M one. Nothing here says anything about image quality at the paper's scale.
- First stage: a small KL-regularised conv autoencoder, down factor f=4 (1x32x32 -> 4x8x8, 1024 -> 256 numbers). Loss is plain L2 plus a small KL weight (1e-4 on a per-element mean). The paper's autoencoder also uses a perceptual loss and a patch-GAN; I use neither (marked `ponytail:` in `autoencoder.py`). Reconstructions will be blurrier than the paper's.
- Latent scale factor 1/std(mu) is applied as in the paper (sec 4.1 / App. G). Latents are the encoder mean, not a fresh sample.
- Diffusion model: the U-Net from 30_ddpm (ResBlocks, GroupNorm, SiLU, time embedding), copied with one added argument (`in_ch`) so the same net runs on 1x32x32 pixels and 4x8x8 latents. No cross-attention, no conditioning (the paper's conditioning is its main extra feature; this entry is unconditional only). No self-attention in the U-Net.
- T=250 with betas scaled 4x (4e-4 to 0.08) instead of T=1000 linear 1e-4 to 0.02, so abar_T stays about the same while sampling is 4x cheaper. Ancestral sampler with sigma^2 = beta, as in 30_ddpm. Adam lr 2e-4, EMA 0.995 (short runs).
- Quality metric: no Inception, so no FID. I train a 784-256-32-10 MLP on real MNIST train (numpy) and report the Frechet distance between Gaussians fitted to its 32-d penultimate features of generated images and of 2000 real test images. It is FID-style only; numbers are not comparable to published FIDs. A floor is reported: the same distance for n real test images (n = the number of samples), because small n biases it upward. Also classifier confidence and class-histogram entropy.
- Compute comparison: counted multiply-accumulates (conv + linear, read from the real tensor shapes of a forward pass; norms and activations ignored) plus measured wall time on whatever machine ran it. Wall times on Kaggle include two processes sharing about 4 cores.

Code: `autoencoder.py` (AE + KL), `unet.py`, `ddpm.py` (loss, sampler, Adam+EMA), `evalnet.py` (classifier, Frechet, MAC counter), `train_ae.py`, `train_diff.py --space pixel|latent`, `compare.py`, `run_kaggle.py`.

Gradcheck (`test_gradcheck.py`, float64, central differences, 20 entries per tensor, abs floor 1e-6, `logs/gradcheck.log`, `figures/gradcheck_summary.png`): all 20 autoencoder tensors (kl_w raised to 0.5 so the KL and reparameterisation path matter) and all 53 latent U-Net tensors (4 in/out channels, 8x8) pass. Worst median relative error 2.1e-08, worst single entry 1.5e-05 (a conv weight, still under the 1e-4 max tolerance). eps sweep over 1e-1 to 1e-11 on four tensors shows a V shape with the minimum at eps=1e-5 (median errors 2e-10 to 1e-9 at the bottom, 1e-3 to 3e-2 at eps=0.1, 8e-4 to 2e-3 at eps=1e-11): truncation error on the right, round-off on the left. A real bug would stay flat. Three injected bugs are all caught (max relative error about 2.0, versus 1e-4 tolerance): GroupNorm backward missing the mean term, Up2 backward using mean instead of sum, AE logvar gradient missing the factor 0.5.

Smoke on real MNIST (`run_kaggle.py --smoke`, 55 s on the Mac, exits 0; AE 20 steps, pixel and latent DDPM 3 steps, T=100, n=4 samples, compare script): every code path runs. Its numbers are meaningless (3 steps, n=4) and are only committed as `*_smoke*` files. One bug found on the way: `grid()` returned an empty array for fewer than 8 images (fixed); T=10 with the scaled beta range gave beta > 1 and NaN (now `schedule` asserts beta < 0.5).

Counted cost (measured from the tensors, not estimated): U-Net forward is 1.15e8 MACs per sample in pixel space and 7.35e6 in latent space (15.6x fewer); the autoencoder decoder adds 7.3e6 once per generated image. Sampling with T=250 is about 2.9e10 MACs per image in pixel space versus 1.9e9 in latent space incl. decoder, about 15x. These are properties of the architecture and need no training.

Not run locally by instruction (the Mac is reserved for other work): AE training, both diffusion runs. They run in the Kaggle notebook (`tools/kaggle/queue/32_latent_diffusion/`). Planned: AE 1500 steps bs 64; pixel DDPM 800 steps; latent DDPM 3200 steps (same net, 4x the steps because each step is about 15x cheaper), checkpoints every 400 steps, final n=96 samples each. One seed only.

## Entry 2 - Results (pending the Kaggle pull)

To fill from `logs/diff_pixel.json`, `logs/diff_latent.json`, `logs/results_table.md`, `figures/compare_pixel_vs_latent.png`, `figures/samples_side_by_side.png`. Caveats to state when filled: one seed, n=96 samples per arm (Frechet distance is noisy at this n, compare with the real-image floor), steps far below the paper's, pixel run may be cut by the deadline, latent run gets more steps than pixel so equal-step and equal-time views must both be read.

## Entry 3 - Kaggle run, results (2026-12-24)

Entry 2 above is the superseded placeholder. Deviations first: the autoencoder stage hit its own time budget (`deadline hit, stopping` in the notebook log) and stopped at step 900, test reconstruction mse 0.0174, so the first stage is under-trained and still falling. The pixel DDPM got only 800 steps because each step took 4.7 s on the shared Kaggle cores; the latent DDPM got 3,200 steps at 0.29 s per step. One seed, 96 generated samples per Frechet distance (so these Frechet numbers are noisy), MNIST 32x32, no conditioning. The metric is a Frechet distance on a small MNIST classifier's 32-d features, not FID. Logs `logs_kaggle/`, figures `figures_kaggle/`. Gradcheck passed in the notebook.

| metric | pixel DDPM | latent DDPM |
|---|---|---|
| U-Net parameters | 414,016 | 415,744 |
| data per sample | 1x32x32 (1024) | 4x8x8 (256) |
| training steps | 800 | 3,200 |
| train time per step (batch 64) | 4.70 s | 0.29 s |
| U-Net MACs per sample, forward | 1.15e8 | 7.35e6 |
| sampling MACs per image (250 steps, plus decoder) | 2.87e10 | 1.84e9 |
| sampling time per image | 6.9 s | 0.44 s |
| final Frechet distance (n=96) | 108.7 | 30.2 |
| classifier confidence (real test 0.974) | 0.751 | 0.741 |
| class entropy (max 2.303, real 2.298) | 1.94 | 2.16 |

Frechet distance over training, same checkpoints for both: at step 400 pixel 2146.9 vs latent 120.1; at step 800 pixel 108.7 vs latent 58.4. The latent model reaches 30.2 at step 3,200.

What it shows: the compute claim holds clearly. For the same U-Net size the latent model costs 15.6x fewer MACs per forward pass, 16x less per sampling image, and trains 16x faster per step. At an equal number of steps (800) it is also better (58.4 vs 108.7), and with the extra steps it fits in the time the pixel model used for roughly a quarter of its steps.

What it does not show: that latent diffusion gives better quality at equal compute budget in a converged setting. The pixel model is far from converged (Frechet 2147 at step 400), so the quality gap at 800 steps is mostly a speed-of-learning gap, and at 96 samples the 108.7 vs 58.4 difference is noisy. Classifier confidence is similar for the two (0.75 vs 0.74), so by that measure digit legibility is not different. The autoencoder is cut short, there is no perceptual loss and no cross-attention conditioning, and nothing here says anything about 256 or 512 pixel natural images.
