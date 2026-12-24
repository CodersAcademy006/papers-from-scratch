# Queue notes: 50_mae (Masked Autoencoder on CIFAR-10, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/50_mae
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs50-mae-cpu

## What runs (each stage has a timeout, whole run has a 150 min deadline)
install (pip wandb matplotlib, 600s) -> write embedded files -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> gradcheck `test_gradcheck.py` (1500s, exits nonzero on fail) -> REAL-data smoke `run_experiments.py --smoke --tag kaggle` (900s; downloads CIFAR-10 from cs.toronto.edu, all 5 configs, 2 epochs on 640 images)
-> full `run_experiments.py --tag kaggle --n-train 50000 --n-test 10000 --epochs 6 --probe-n 20000 --quick-n 2000 --log-every 20 --deadline-min <left>` -> wandb sync (only if offline) -> zip.
Full = 5 pretrain configs (mask 25/50/75/90 normalised + 75 raw) x 2340 steps, plus a random-init baseline probe.

## Runtime
Estimate 15-20 min per config on a loaded 4-core CPU (0.4 s/step at batch 128 on the Mac), so 80-100 min total. If Kaggle is slower the deadline skips or cuts the LAST configs (order: mr25, mr50, mr75, mr90, mr75_raw); truncated configs are marked "(cut)" in the summary. Needs internet ON (CIFAR-10, pip).
Local checks done: notebook cells run end to end on this Mac (gradcheck PASS, real-data smoke, full stage shrunk to one config on 256 images).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs50-mae-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/50_mae/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), and src/wandb/ (offline runs, only when no WANDB_API_KEY secret; the sync cell tries `wandb sync --sync-all || wandb sync --yes` because newer wandb dropped --sync-all).

## What to commit (branch paper/50-mae, issue #45)
    cd 50_mae/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/kaggle_*.json, logs/kaggle_summary.md, logs/kaggle_run.log, logs/gradcheck.log (rename gradcheck_kaggle.log) into 50_mae/logs/
    copy figures/kaggle_*.png into 50_mae/figures/
Then add a JOURNAL entry with the Kaggle table next to the local one (Entry 4 is only 80 steps and does not beat random init), re-read the mask-ratio and target claims, and `wandb sync` the pulled src/wandb dir if offline.
Do not commit kaggle_out/, smoke_* files, or the zips.
