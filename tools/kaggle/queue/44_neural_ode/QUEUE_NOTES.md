# Queue notes: 44_neural_ode (Neural ODE on MNIST, 5 configs x 5 seeds, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/44_neural_ode
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs44-node-cpu

## What runs (each stage has a timeout, whole run has a 120 min deadline)
install (pip wandb matplotlib, 600s) -> write embedded files -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> gradcheck `test_gradcheck.py` (1500s, float64, includes eps sweep + negative controls + full-model check)
-> REAL-data smoke `run_experiments.py --smoke` (900s, downloads MNIST, 3000 train rows, every config, K sweep, agreement, memory sweep, figures)
-> full `run_experiments.py --epochs 30 --seeds 5 --seed0 100 --tag kaggle --deadline-min <left>` -> wandb sync (only if offline) -> zip.
Seeds 100-104 (local run used 0-1). Configs: resnet6, rknet_rk4_K2, odenet_rk4_K2, rknet_euler_K6, odenet_euler_K6.

## Runtime
Local Mac: ~2-3 s per epoch per config, so full run is 5 x 5 x 30 epochs, roughly 30-60 min on Kaggle CPU. If the deadline hits, remaining runs are skipped and the summary is written from what finished.
Needs internet ON (MNIST from ossci-datasets.s3.amazonaws.com via curl, pip).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs44-node-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/44_neural_ode/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/44-neural-ode, issue #39)
    cd 44_neural_ode/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/kaggle_*.json, logs/kaggle_summary.md, logs/gradcheck.json (rename gradcheck_kaggle.json) into 44_neural_ode/logs/
    copy figures/kaggle_*.png into 44_neural_ode/figures/
Then add a JOURNAL entry: Kaggle mean +- std over seeds 100-104 next to the local numbers, and `wandb sync` the unzipped wandb dir if offline.
Do not commit kaggle_out/, the smoke_* files, or the zips.
