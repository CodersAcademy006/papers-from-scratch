# 28 — Auto-Encoding Variational Bayes (VAE)

Kingma & Welling 2013, arXiv:1312.6114. Numpy, manual backward, MNIST.

## Entry 3 - Corrected 200-image marginal likelihood from Kaggle (2026-12-25)

Deviations first:
- This is a retrained Nz=3 model, not the checkpoint behind Entry 1. The Kaggle notebook trained its own Nz=3 (100 hidden) model for 12000 steps (final test ELBO -151.74, `logs_kaggle/train_nz3_h100.log`), then ran the fixed estimator on 200 test images. Mean ELBO on those 200 images is -148.31 here against -142.1 in Entry 1, so the old and new absolute numbers are not comparable. The comparison that counts is the gap between estimators on the same model.
- Outputs live in `logs_kaggle/` and `figures_kaggle/`; the Mac copies in `logs/` and `figures/` are unchanged. The Kaggle log is the raw notebook json (`logs_kaggle/kaggle_notebook_log.json`). `wandb sync` returned rc 1 in the notebook, so no online wandb run exists; the offline zip was not copied (not needed, over the no-binary rule).
- Same fixed code as Entry 2 (encoder-start chains, 20-nat chain screen). 8 chains were dropped by the screen across the 200 images (`chains_dropped` 8), so the guard did fire here, unlike the 12-image check.

Result (`logs_kaggle/marginal_ll.json`, `figures_kaggle/marginal_ll.png`, n=200, 3418 s on Kaggle CPU):
- HMC log p(x) -146.81, importance sampling log p(x) -147.00, mean ELBO -148.31, HMC accept 0.803, mean step 0.146.
- HMC minus ELBO +1.50 nats, importance minus ELBO +1.31 nats. Mean |HMC - IS| is 0.27 nats.
- The old -170.5 HMC number (28 nats below the ELBO) is gone: the gap is now positive and the two independent estimators agree within about 0.2 nats on average. That is the sane ordering (log p(x) >= ELBO on average).
- Per image the order is not strict: importance sampling is above the ELBO on 134 of 200 images and below it on 66 (worst -1.59 nats); HMC is below the ELBO on 65. A finite-sample estimate can undershoot the bound on single images, so only the mean is a valid check.

Validation rerun on Kaggle (`logs_kaggle/validate_hmc.json`, 238 s): linear-Gaussian error within 0.021 nats per image (mean abs 0.0080). Real model, 12 images: old procedure minus importance sampling is -10.5 nats mean (images 5 and 9 at -81.4 and -45.1 reproduce the bug); fixed minus importance +0.025 mean, max |gap| 0.34. Entry 2 quoted -46.8 and +0.26 from the local trained model; the Kaggle model gives different numbers for the same test, and the sign and size of the fix agree.

Not established: this is one trained model, one seed, 200 images; it does not show the estimator is right for multimodal posteriors beyond what the 12-image check exercised. The 8 dropped chains mean the 20-nat screen is part of the estimator and the numbers depend on it. The retrained model's test ELBO (-151.74) is worse than the -142.1 level of Entry 1, which is a different training outcome and is not explained here.

## Entry 2 — HMC marginal-likelihood estimator fixed (2026-12-25)

Deviations first:
- Chains now start at the encoder posterior (mean + 2x sd noise) instead of the prior N(0, I). Any start is valid MCMC, but this one is not independent of the model. The estimator itself (Gaussian q fitted to HMC samples, harmonic-style identity) is unchanged.
- Added a chain screen: a chain whose mean log joint is more than 20 nats below the best chain of that image is dropped before fitting q (logged as `chains_dropped`). With encoder starts it dropped 0 chains in validation; it exists as a guard and is only exercised by the prior-start control.
- The full 200-image Nz=3 number is NOT re-run yet; it is queued as a Kaggle notebook. Only 12 test images were compared locally.

Cause: not the leapfrog sign, step adaptation, Jacobian or weights. On a linear-Gaussian decoder the unchanged algorithm already matched the exact log p(x). On the real Nz=3 model, per-chain means showed ~20% of chains for some images sitting in a far-tail mode with log joint -221 against -124 for the rest (image 4 of the test set; z2 std 1.25 against 0.12 for the encoder). Chains started from the prior got trapped there, the Gaussian q fitted to the pooled samples became far wider than the real posterior, and q/joint blew up on the evaluation samples: log p(x) underestimated by 92 nats for that image, 28 nats on average over 200 images.

Validation (`validate_hmc.py`, `logs/validate_hmc.json`, 28 s on the Mac):
- Linear-Gaussian decoder, 3-D latent, 20 outputs, exact log p(x): estimate minus exact per image within 0.021 nats, mean abs 0.008.
- Real MNIST, 12 test images, trained Nz=3 model: old procedure (prior start, no screen) minus importance sampling = -46.8 nats mean (negative control, reproduces the bug). Fixed minus importance sampling = +0.26 mean. The largest gap, image 8 (+2.9), is the importance sampler undershooting: with K=100000 encoder samples it gives -239.0/-239.8/-239.5 against HMC -237.7, so the encoder proposal has heavy-tail trouble there and the HMC estimate is the higher (better) one.
- Gradcheck rerun after the change: ALL PASS (`logs/gradcheck_rerun_1225.log`, bm median 6.7e-10). Gradcheck does not cover the estimator; the validation script does.

Not established at the time: the old 200-image -170.5 / importance -140.1 numbers in Entry 1 stay as measured with the old code. The corrected 200-image comparison is in Entry 3. The linear-Gaussian case has a unimodal Gaussian posterior, so it tests the estimator maths, not multimodality; multimodality is covered only by the real-model check on 12 images.

## Entry 1 — Full runs finished on Kaggle (2026-12-24)

Three CPU kernels on the official account (`vae28-job-a/b/c`), outputs pulled into `28_vae/logs` and `28_vae/figures`. Smoke-run artefacts are kept and labelled `_smoke`.

- Fig 2 style latent-size sweep (test ELBO, nats, higher is better): nz=20 gives -110.60 with 20 active units, nz=200 gives -110.38 with 70 active units. Larger latent adds almost no ELBO and most of its units collapse (inactive), the same posterior-collapse pattern the paper discusses. Raw: `logs/fig2_table.json`, `logs/history_nz*.json`, figure `figures/fig2_latent_dims.png`.
- 2-D latent manifold and scatter (`figures/manifold_2d.png`, `latent_scatter_2d.png`) from the nz=2 run.
- Marginal-likelihood check (`logs/marginal_ll.json`, `figures/marginal_ll.png`, 200 test images): importance-sampling log p(x) is -140.1 against mean ELBO -142.1, so importance sampling sits 2.0 nats ABOVE the ELBO as it should. The HMC-based estimate is -170.5, which is 28 nats BELOW the ELBO. A valid estimator of log p(x) cannot sit below a lower bound on average, so the HMC estimator here is broken or badly mis-tuned (accept rate 0.80, step 0.11). I do not trust or claim the HMC number (superseded by Entry 3); the importance-sampling number is the one to quote, and the HMC path needs debugging before the paper's Fig 3 comparison counts.

Not verified by me: the training histories beyond the numbers above. Gradcheck was green on the branch earlier (`logs/gradcheck.log`).


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. ALL GRADCHECKS PASS (bm median 6.7e-10). **Known issue (fixed 2026-12-25, see Entry 2):** the HMC marginal-likelihood estimator was 28 nats below the ELBO because prior-started chains got trapped in a far-tail mode. Fixed and validated on a linear-Gaussian case and 12 real images; the 200-image HMC number in Entry 1 is stale until the Kaggle rerun lands.
