# 35 A3C, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs35-a3c-cpu (CPU, internet on, private). Files: pfs35-a3c-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/35-a3c, folder 35_a3c/ (notebook embeds a3c.py train.py test_gradcheck.py figures.py run_kaggle.py).
Rebuild (from the repo root) after any code change:
    python tools/make_notebook.py tools/kaggle/queue/35_a3c/pfs35-a3c-cpu.ipynb 35_a3c "a3c.py train.py test_gradcheck.py figures.py run_kaggle.py" 35_a3c "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE --seeds 5 --acro-seeds 2" 80
then patch it (gymnasium in pip, OPENBLAS/OMP/MKL_NUM_THREADS=1, stage timeouts: gradcheck 300 s, smoke 600 s, full = left*60+180 s, wandb sync 300 s, wandb_offline.zip). The patched notebook in this folder is the one that was dry-run locally.

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/35_a3c && kaggle kernels push -p .
Optional Kaggle secret WANDB_API_KEY (else wandb offline, zipped). Accelerator None.

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, eps sweep, negative control) -> REAL-env smoke (A3C + A2C x CartPole + Acrobot, 4000 steps, wandb) -> full grid -> wandb sync -> zip.
Full grid, in order: (1) CartPole speedup, A3C and A2C at 1/2/4 workers, 5 seeds, ONE job at a time (clean wall-clock), stop at mean-50 return 195, <=200k steps, 1.5 min cap; (2) CartPole ablation n-step 1/5/20 and entropy 0/0.01/0.05, A3C 2 workers, 5 seeds, 150k steps, 2 jobs in parallel; (3) Acrobot speedup, same 6 arms, 2 seeds, stop at -100, <=1.5M steps, 3 min cap; (4) Acrobot ablation, 2 seeds, 1M steps, 3 min cap. 77 jobs.
Deadline 80 min for the whole notebook (hard stages add at most ~3 min); a job only starts if it finishes before the deadline (checked every second in the scheduler) and each job has its own --deadline checked inside every worker loop plus a hard kill; failed jobs are skipped. Phases are in priority order, so a Kaggle slowdown drops Acrobot ablations first.
Runtime estimate: local Mac total for the CartPole part (33 jobs, 3 seeds) was 2.7 min; Kaggle ~4-5x slower with 5 seeds -> ~25 min; Acrobot part is capped at <=3 min per job, <=36 min speedup + <=15 min ablation. Expected ~60-80 min. Dry-run verified locally: the whole notebook executed end to end with the grid replaced by --tiny (22 jobs, exit 0, smoke 4/4).
Caveat: speedup numbers need 4 free cores. Kaggle CPU kernels have 4 vCPUs (check the printed 'cpus'); if it prints 2, the 4-worker arm is oversubscribed and its wall-clock must be reported as such.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs35-a3c-cpu -p /tmp/pfs35
Files: out.zip (logs/*.json, *.log, *-theta.npy, results_table.md, gradcheck.json, driver_summary.json), figs.zip (figures/*.png), wandb_offline.zip.
Check first: logs/driver_summary.json (any rc != 0), gradcheck.json passed true.

## Commit (branch paper/35-a3c, folder 35_a3c/)
Unzip out.zip and figs.zip into 35_a3c/ (prefix is empty for the Kaggle run, local files use local-/localac-). Commit logs/*.json, *.log, results_table.md, figures/*.png; not wandb dirs. Add an Entry to JOURNAL.md with results_table.md numbers; push with git push origin HEAD:paper/35-a3c.
