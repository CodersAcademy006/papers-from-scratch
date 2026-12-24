# 36 PPO, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs36-ppo-cpu (CPU, internet on, private). Files: pfs36-ppo-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/36-ppo, folder 36_ppo/ (notebook embeds nn.py ppo.py train.py test_gradcheck.py figures.py run_kaggle.py; rebuild with the make_notebook.py command in the PR if the code changes).

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/36_ppo && kaggle kernels push -p .
Optional: add Kaggle secret WANDB_API_KEY (else wandb runs offline and is zipped). Accelerator None.

## What it runs
install (wandb matplotlib gymnasium) -> files -> wandb fallback -> gradcheck (float64 + eps sweep) -> REAL-env smoke (12 runs: 6 arms x CartPole/Pendulum, 3 iterations each) -> full grid (4 parallel, 1 thread each) -> wandb sync -> zip.
Full grid, priority order: CartPole clip0.2 / noclip / adaptive-KL x 5 seeds (200k steps), Pendulum same 3 arms x 5 seeds (400k), CartPole clip0.1 / clip0.3 / fixed-KL x 5 seeds, Pendulum same x 3 seeds. 54 jobs.
Deadline 140 min for the whole notebook; no new job starts in the last 20 min; per-job deadline 12 min (CartPole) / 18 min (Pendulum), hard kill 25 min; failed jobs are skipped.
Runtime estimate: ~1-2 min per CartPole job and ~3-4 min per Pendulum job on a loaded Mac core, so about 40-60 min on 4 Kaggle cores. Verified locally: the whole notebook executed end to end on a tiny 6-job grid (DRIVER_TEST=1) with exit 0, smoke 12/12 ok.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs36-ppo-cpu -p /tmp/pfs36
Files: out.zip (logs/*.json, *.log, *-weights.npz, results_table.md, gradcheck.json, driver_summary.json), figs.zip (figures/*.png), wandb_offline.zip.

## Commit (branch paper/36-ppo, folder 36_ppo/)
Unzip out.zip into 36_ppo/ (logs/) and figs.zip into 36_ppo/ (figures/). Keep local run files (cartpole-*-s0..2) or let the Kaggle seeds overwrite them (same tags, 5 seeds supersede). Commit logs/*.json, *.log, results_table.md, figures/*.png. Do not commit wandb dirs (gitignored). Add an Entry 5 to JOURNAL.md with the results_table.md numbers (eps 0.1/0.2/0.3, fixed KL, Pendulum three-way), then push with git push origin HEAD:paper/36-ppo.
Check first: logs/driver_summary.json (any rc != 0), gradcheck.json passed true.
