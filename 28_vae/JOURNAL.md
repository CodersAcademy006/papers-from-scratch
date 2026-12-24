# 28 — Auto-Encoding Variational Bayes (VAE)

Kingma & Welling 2013, arXiv:1312.6114. Numpy, manual backward, MNIST.

## Entry 1 — Full runs finished on Kaggle (2026-12-24)

Three CPU kernels on the official account (`vae28-job-a/b/c`), outputs pulled into `28_vae/logs` and `28_vae/figures`. Smoke-run artefacts are kept and labelled `_smoke`.

- Fig 2 style latent-size sweep (test ELBO, nats, higher is better): nz=20 gives -110.60 with 20 active units, nz=200 gives -110.38 with 70 active units. Larger latent adds almost no ELBO and most of its units collapse (inactive), the same posterior-collapse pattern the paper discusses. Raw: `logs/fig2_table.json`, `logs/history_nz*.json`, figure `figures/fig2_latent_dims.png`.
- 2-D latent manifold and scatter (`figures/manifold_2d.png`, `latent_scatter_2d.png`) from the nz=2 run.
- Marginal-likelihood check (`logs/marginal_ll.json`, `figures/marginal_ll.png`, 200 test images): importance-sampling log p(x) is -140.1 against mean ELBO -142.1, so importance sampling sits 2.0 nats ABOVE the ELBO as it should. The HMC-based estimate is -170.5, which is 28 nats BELOW the ELBO. A valid estimator of log p(x) cannot sit below a lower bound on average, so the HMC estimator here is broken or badly mis-tuned (accept rate 0.80, step 0.11). I do not trust or claim the HMC number; the importance-sampling number is the one to quote, and the HMC path needs debugging before the paper's Fig 3 comparison counts.

Not verified by me: the training histories beyond the numbers above. Gradcheck was green on the branch earlier (`logs/gradcheck.log`).


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. ALL GRADCHECKS PASS (bm median 6.7e-10). **Known issue:** the HMC marginal-likelihood estimator is wrong (28 nats below the ELBO, should be at or above). The gradchecks do not cover it. Do not quote any HMC log-likelihood number from this paper; the importance-sampling estimate is the only usable one, and it still needs an independent check.
