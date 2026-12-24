# Queue notes: 43_gat (GAT on Cora + Citeseer, 10 seeds, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/43_gat
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs43-gat-cpu

## What runs (all inside the notebook, each stage has a timeout, whole run has a 200 min deadline)
install (pip wandb matplotlib, 600s) -> write embedded files -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> gradcheck `test_gradcheck.py` (1500s) -> REAL-data smoke `run_experiments.py --smoke` (900s, downloads Cora + Citeseer, all 8 configs, 3 epochs, figures)
-> full `run_experiments.py --seeds 10 --seed0 100 --tag kaggle --deadline-min <left>` -> wandb sync (only if offline) -> zip.
Seeds 100-109 (local run used 0-9). 8 configs x 10 seeds x 15-45 s each, single process.

## Runtime
Estimate 60 to 90 min on Kaggle CPU (local Mac, 3 processes in parallel: about 30 min for the same 80 runs). If the deadline hits, the run stops launching new runs and still writes results + figures from what finished.
The notebook cells were executed locally end to end (gradcheck, real-data smoke, full run shrunk to 1 seed x 5 epochs, zips), all rc 0 except `wandb sync` (needs login, expected when offline).
Needs internet ON (Planetoid files from raw.githubusercontent.com, pip).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs43-gat-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/43_gat/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/43-gat, issue #38)
    cd 43_gat/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .   # gives logs/ and figures/
    copy logs/kaggle_*.json, logs/kaggle_*_attn.npz, logs/kaggle_results.json, logs/kaggle_summary.md, logs/gradcheck.log (rename to gradcheck_kaggle.log) into 43_gat/logs/
    copy figures/kaggle_*.png into 43_gat/figures/
Then add a JOURNAL entry: Kaggle mean +- std over seeds 100-109 next to the local numbers, and `wandb sync` the unzipped wandb dir if offline.
Do not commit kaggle_out/ itself, the smoke_* files, or the zips.
