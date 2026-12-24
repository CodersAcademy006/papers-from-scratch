# 28 VAE, HMC marginal-likelihood rerun, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs28-vae-hmc-cpu (CPU, internet on, private). Source: branch paper/28-vae-hmc, folder 28_vae/ (embeds vae.py mnist_data.py train.py manifold.py marginal_ll.py validate_hmc.py test_gradcheck.py).
Rebuild from the repo root with make_notebook.py for group 28_vae (gradcheck "test_gradcheck.py", smoke "marginal_ll.py --smoke", full "marginal_ll.py --n-eval 200 --epochs 20 --deadline-min DEADLINE", 120 min), then patch: BLAS threads=1, WANDB_CONSOLE=off, stage timeouts 300/600/left*60+180, validate_hmc.py stage after the full run, `wandb sync --yes` (`--sync-all` is removed in current wandb), wandb_offline.zip.

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/28_vae_hmc && kaggle kernels push -p .

## What it runs
install -> files -> wandb fallback -> gradcheck -> REAL MNIST smoke (marginal_ll.py --smoke, 8 images) -> full: train Nz=3 / 100 hidden for 20 epochs (capped at 40% of the deadline), then HMC and importance-sampling log p(x) on 200 test images in chunks of 20 (deadline checked between chunks) -> validate_hmc.py (linear-Gaussian exact check + real-model check) -> zip.
Estimate: 20-45 min on Kaggle CPU (Mac: 12 images in 11 s; training time is the unknown). Deadline 120 min.
Verified locally: the whole notebook executed end to end in a scratch copy with n-eval 8 and 1 epoch (exit 0, gradcheck PASS, smoke ok, validate PASS).

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs28-vae-hmc-cpu -p /tmp/pfs28hmc
Check logs/marginal_ll.json: mean_gap_hmc_minus_elbo must be >= 0, chains_dropped, mean_abs_hmc_minus_imp (importance can sit below HMC on hard images), logs/validate_hmc.json passed true. Then add Entry 3 to 28_vae/JOURNAL.md with the 200-image numbers and commit logs/figures on the paper/28-vae-hmc branch.
