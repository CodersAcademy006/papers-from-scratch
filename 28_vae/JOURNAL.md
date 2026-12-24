# 28 — Auto-Encoding Variational Bayes (VAE)

Kingma & Welling 2013, arXiv:1312.6114. Numpy, manual backward, MNIST.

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

Not established: the old 200-image -170.5 / importance -140.1 numbers in Entry 1 stay as measured with the old code. The corrected 200-image comparison needs the Kaggle run (`tools/kaggle/queue/28_vae_hmc`). The linear-Gaussian case has a unimodal Gaussian posterior, so it tests the estimator maths, not multimodality; multimodality is covered only by the real-model check on 12 images.

## Entry 1 — Full runs finished on Kaggle (2026-12-24)

Three CPU kernels on the official account (`vae28-job-a/b/c`), outputs pulled into `28_vae/logs` and `28_vae/figures`. Smoke-run artefacts are kept and labelled `_smoke`.

- Fig 2 style latent-size sweep (test ELBO, nats, higher is better): nz=20 gives -110.60 with 20 active units, nz=200 gives -110.38 with 70 active units. Larger latent adds almost no ELBO and most of its units collapse (inactive), the same posterior-collapse pattern the paper discusses. Raw: `logs/fig2_table.json`, `logs/history_nz*.json`, figure `figures/fig2_latent_dims.png`.
- 2-D latent manifold and scatter (`figures/manifold_2d.png`, `latent_scatter_2d.png`) from the nz=2 run.
- Marginal-likelihood check (`logs/marginal_ll.json`, `figures/marginal_ll.png`, 200 test images): importance-sampling log p(x) is -140.1 against mean ELBO -142.1, so importance sampling sits 2.0 nats ABOVE the ELBO as it should. The HMC-based estimate is -170.5, which is 28 nats BELOW the ELBO. A valid estimator of log p(x) cannot sit below a lower bound on average, so the HMC estimator here is broken or badly mis-tuned (accept rate 0.80, step 0.11). I do not trust or claim the HMC number; the importance-sampling number is the one to quote, and the HMC path needs debugging before the paper's Fig 3 comparison counts.

Not verified by me: the training histories beyond the numbers above. Gradcheck was green on the branch earlier (`logs/gradcheck.log`).


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. ALL GRADCHECKS PASS (bm median 6.7e-10). **Known issue (fixed 2026-12-25, see Entry 2):** the HMC marginal-likelihood estimator was 28 nats below the ELBO because prior-started chains got trapped in a far-tail mode. Fixed and validated on a linear-Gaussian case and 12 real images; the 200-image HMC number in Entry 1 is stale until the Kaggle rerun lands.
