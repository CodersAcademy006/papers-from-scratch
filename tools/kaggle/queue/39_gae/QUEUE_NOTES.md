# Queue notes: 39_gae (GAE lambda x gamma sweep, 10 seeds, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/39_gae
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs39-gae-cpu

## What runs (each stage has a timeout, whole run has a 120 min deadline)
install (pip wandb matplotlib gymnasium, 600s) -> write embedded files (gae.py estimator_study.py run_experiment.py figures.py test_gradcheck.py)
-> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists) -> gradcheck + GAE recursion check `test_gradcheck.py`
-> REAL-env smoke `run_experiment.py --smoke` (gymnasium CartPole + Acrobot, tiny sizes, estimator study, figures)
-> full `run_experiment.py --stage all --seeds 10 --seed0 100 --procs 4 --tag kaggle --cp-iters 60 --ac-iters 100 --study-states 150 --deadline-min <left>`
-> wandb sync (only if offline) -> zip.
Training grid: 2 envs x 3 gamma x 6 lambda x 10 seeds = 360 runs (seed-major, so every seed finishes the full grid before the next starts; jobs past the deadline are skipped). Then the bias/variance study (150 states x 2 actions, K=40, K_ref=80, H=250, 3 gammas x rough/fitted V).
wandb: seed 100 of every config + the study go to wandb (project papers-from-scratch, group 39_gae); other seeds only in logs/*.json.

## Runtime
Local Mac: CartPole 144 runs x 40 iters took a few minutes with 3 procs. Expect roughly 20 to 40 min on Kaggle CPU (Acrobot env is the slow part). Not measured on Kaggle.

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs39-gae-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/39_gae/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/39-gae, issue #34)
    cd 39_gae/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/kaggle_*.json, logs/kaggle_*_table.md, logs/kaggle_train_summary.log into 39_gae/logs/ ; figures/kaggle_*.png into 39_gae/figures/
Then add a JOURNAL entry with the 10-seed tables next to the local ones, and `wandb sync` the unzipped wandb dir if offline.
Do not commit kaggle_out/, the smoke_* files, or the zips.
