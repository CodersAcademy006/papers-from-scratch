# 28_vae HANDOFF (branch paper/28-vae, issue #23)

## Done
- vae.py: numpy VAE (Gaussian encoder, Bernoulli decoder, tanh, analytic KL, reparameterisation, Adagrad, hand backward, grad_z of log joint for HMC).
- test_gradcheck.py: passed first run (10 tensors median ~1e-9, KL closed form vs MC, grad_z). figures/gradcheck_summary.png, logs/gradcheck.log.
- train.py (wandb live, 15+ keys, deadline, smoke), lr_probe.py (picked 0.01; 0.02 close; 0.1 diverges, KL ~1e8, Adagrad first step = +-lr per weight).
- manifold.py, marginal_ll.py (HMC App. D estimator + importance cross-check), run_fig2.py: written, smoke-tested on real MNIST (HMC vs importance agree to 0.06 nats on 8 images; both above ELBO as they must).

## Not done
- No full training runs: Fig 2 (Nz 3,5,10,20,200), 2-D manifold, binarised run, Nz=3 marginal likelihood. No real-number results or JOURNAL.md yet.
- Kaggle pushes failed: "Maximum batch CPU session count of 5 reached" on account srijan1upadhyay (slots held by other work). No kernel is running.
- Dataset srijan1upadhyay/vae28-code was created (private, code copy; re-upload with `kaggle datasets version -p kaggle/code -m msg` if code changes).

## Next command
cd 28_vae/kaggle && kaggle kernels push -p kA   (then kB, kC; each smoke-first, WANDB offline, ~8h cap, 60 epochs, 5400 s per run)
Then `kaggle kernels output srijan1upadhyay/vae28-job-a -p out_a` (b, c), copy logs/ figures/ checkpoints/ in, `wandb sync` the offline runs, rerun `manifold.py` locally (loads checkpoints, seconds), `run_fig2.py --plot-only --nzs 3 5 10 20 200`, write JOURNAL.md (gradcheck passed first time, lr 0.1 divergence, honest ELBO vs paper, grayscale vs binarised gap).

## Open questions
- Kaggle slot free-up, or use second account (~/.kaggle_account2)?
- Local alternative if slots stay full: tiny budgets only per coordinator rule.
