# Queue notes: 49_simclr (SimCLR on CIFAR-10, numpy, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/49_simclr
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs49-simclr-cpu

## What runs (all inside the notebook, each stage has a timeout, whole run has a 170 min deadline)
install (pip wandb matplotlib, 600s) -> write embedded files (simclr.py layers.py run_experiments.py test_gradcheck.py) -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> gradcheck `test_gradcheck.py` (1500s, float64, eps sweep, 3 negative controls)
-> REAL-data smoke `run_experiments.py --smoke` (900s, downloads CIFAR-10 from cs.toronto.edu, all 7 configs, 3 steps, figures)
-> full `run_experiments.py --tag kaggle --steps 1200 --seeds 2 --seed0 100 --probe-every 300 --deadline-min <left>` -> wandb sync (only if offline) -> zip.
Configs: random (untrained baseline), base (MLP head, tau 0.5, crop+colour), tau0.1, tau1.0, nohead, aug_crop, aug_color; x 2 seeds (100, 101) = 14 jobs.
Each job gets (time left / jobs left) as its cap and stops training early if it would overrun, so the deadline always holds. The cap is logged (`steps_done` vs `steps_planned` in each json).

## Runtime
Local Mac: 0.4 s/step at batch 128 (256 views), so 1200 steps = 8 min per job. Kaggle CPU (4 cores) is probably 1.5 to 2.5x slower: expect 12 jobs x 12-20 min, so the 170 min deadline will likely cut steps to about 600-900 for some jobs. If you want the full 1200 steps everywhere, raise DEADLINE_MIN in cell 2 (no hard session limit hit before 9 h) or drop `--seeds 2` to 1.
Needs internet ON (CIFAR-10 tarball 163 MB, pip, wandb).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs49-simclr-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/49_simclr/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/49-simclr, issue #44)
    cd 49_simclr/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/kaggle_*.json (not kaggle_summary.md renamed), logs/kaggle_results.json, logs/kaggle_summary.md, logs/gradcheck.log (rename gradcheck_kaggle.log) into 49_simclr/logs/
    copy figures/kaggle_*.png into 49_simclr/figures/
Then add a JOURNAL entry: Kaggle mean +- std over seeds 100-101 next to the local numbers, and `wandb sync` the unzipped wandb dir if offline.
Do not commit kaggle_out/, the smoke_* files, or the zips.
