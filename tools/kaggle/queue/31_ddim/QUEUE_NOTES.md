# Queue notes: 31_ddim (DDIM sampler on the paper-30 DDPM, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/31_ddim
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs31-ddim-cpu

## What runs (each stage has a timeout, whole run has a 110 min deadline checked inside the sampling loops)
install -> write embedded files (incl. paper-30 EMA weights, 1.6 MB, 7,550 training steps) -> wandb offline unless WANDB_API_KEY secret
-> `test_ddim.py` unit tests -> REAL-MNIST smoke `run_ddim.py --smoke` -> full: classifier (5 epochs numpy MLP), eta {0,.2,.5,1} x S {10,20,50,100} at n=64,
inversion S {10,20,50,100} n=32, slerp vs linear interpolation, then S=1000 for eta 0 and 1 (n=32) and S=1000 inversion (n=8). Order is priority order, deadline skips the tail.
Estimate on Kaggle CPU (3-5x the Mac, ~2.2 s per 64-image forward): grid ~26 min, inversion ~7 min, S=1000 ~40-50 min. Total about 90 min.

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs31-ddim-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/31_ddim/kaggle_out
out.zip (logs/results_kaggle.json), figs.zip, wandb_offline.zip. Commit results_kaggle.json and kaggle_* figures (not smoke_*); add a JOURNAL entry next to the local numbers.
