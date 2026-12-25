# Queue notes: 42_gcn (GCN on Cora, 10 seeds, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/42_gcn
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs42-gcn-cpu

## What runs (all inside the notebook, each stage has a timeout, whole run has a 60 min deadline)
install (pip wandb matplotlib, 600s) -> write embedded files -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> gradcheck `test_gradcheck.py` (1500s) -> REAL-data smoke `run_experiments.py --smoke` (900s, downloads Cora, every ablation config, 3 epochs, figures)
-> full `run_experiments.py --seeds 10 --seed0 100 --tag kaggle --deadline-min <left>` -> wandb sync (only if offline) -> zip.
Seeds 100-109 (local run used 0-9). 8 configs x 10 seeds x ~4 s.

## Runtime
About 6 to 10 min total on Kaggle CPU (local Mac: gradcheck ~1 min, full run 4.8 min). The notebook cells were executed locally end to end with the full run shrunk to 1 seed x 5 epochs, all rc 0.
Needs internet ON (Cora from raw.githubusercontent.com, pip).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs42-gcn-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/42_gcn/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/42-gcn, issue #37)
    cd 42_gcn/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .   # gives logs/ and figures/
    copy logs/kaggle_*.json, logs/kaggle_results.json, logs/kaggle_summary.md, logs/gradcheck.log (rename to gradcheck_kaggle.log) into 42_gcn/logs/
    copy figures/kaggle_*.png into 42_gcn/figures/
Then add a JOURNAL entry: Kaggle mean +- std over seeds 100-109 next to the local 81.67 +- 0.59, and `wandb sync` the unzipped wandb dir if offline.
Do not commit kaggle_out/ itself, the smoke_* files, or the zips.
