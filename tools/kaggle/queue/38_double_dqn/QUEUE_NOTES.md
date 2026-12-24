# 38 Double DQN, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs38-ddqn-cpu (CPU, internet on, private). Files: pfs38-ddqn-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/38-double-dqn, folder 38_double_dqn/ (notebook embeds nn.py dqn.py train.py test_gradcheck.py figures.py run_kaggle.py; rebuild with tools/make_notebook.py then re-apply the patch: add gymnasium to pip install, wandb_offline.zip, `wandb sync --sync-all || wandb sync --yes`).

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/38_double_dqn && kaggle kernels push -p .
Optional: Kaggle secret WANDB_API_KEY (else offline, zipped). Accelerator None.

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, double-Q target path, eps sweep) -> REAL-env smoke (4 runs: CartPole/Acrobot x DQN/Double DQN, 800 steps) -> full grid 8 seeds x 2 algos x 2 envs = 32 jobs at 100k steps, 4 parallel single-thread -> figures.py -> wandb sync -> zip.
Deadline 100 min whole notebook; no new job in the last 8 min; per-job deadline 9 min, hard kill 14 min. Local: 1.5-1.8 min per job, so the grid is ~15-20 min on 4 cores. Smoke path + gradcheck executed locally from the notebook's embedded files, exit 0.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs38-ddqn-cpu -p /tmp/pfs38
Files: out.zip (logs: *.json *.log weights, results_table.md, gradcheck.json, driver_summary.json), figs.zip, wandb_offline.zip.

## Commit (branch paper/38-double-dqn, folder 38_double_dqn/)
Unzip out.zip logs into 38_double_dqn/logs and figs.zip into 38_double_dqn/figures (8 seeds supersede the local 3, same tags). Check driver_summary.json rc and gradcheck.json first. Add Entry 5 to JOURNAL.md with the new results_table.md, rewrite Entry 4 if the bias gap changes with 8 seeds. No wandb dirs. Push with git push origin HEAD:paper/38-double-dqn.
