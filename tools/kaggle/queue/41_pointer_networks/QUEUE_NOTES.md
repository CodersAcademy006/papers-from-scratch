# 41 Pointer Networks, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs41-pointer-networks-cpu (CPU, internet on, private). Files: pfs41-pointer-networks-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/41-pointer-networks, folder 41_pointer_networks/ (notebook embeds ptrnet.py tasks.py train.py run_grid.py figures.py test_gradcheck.py).
Rebuild from the repo root after any code change:
    python tools/make_notebook.py tools/kaggle/queue/41_pointer_networks/pfs41-pointer-networks-cpu.ipynb 41_pointer_networks "ptrnet.py tasks.py train.py run_grid.py figures.py test_gradcheck.py" 41_pointer_networks "test_gradcheck.py" "run_grid.py --tag smoke --smoke --parallel 1 --wandb" "run_grid.py --tag kaggle --steps 8000 --seeds 2 --parallel 4 --deadline DEADLINE --job_min 60 --eval_every 1000 --wandb" 130
then patch with /private/tmp/claude-501/s/914087445333/scratchpad/patch_nb41.py (BLAS threads 1, WANDB_CONSOLE=off, gradcheck timeout 300 s, smoke 600 s, `wandb sync --yes`, wandb_offline.zip).

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/41_pointer_networks && kaggle kernels push -p .
Optional Kaggle secret WANDB_API_KEY (else wandb offline, zipped). Accelerator None.

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, 7 configs, eps sweep, 4 negative controls) -> smoke (9 arms x 30 steps, all code paths, wandb) -> full grid -> wandb sync -> zip.
Full grid: 3 tasks (hull, sort, tsp) x 3 heads (ptr, att, plain) x 2 seeds = 18 jobs, 8000 steps each, batch 64, 4 jobs in parallel, deadline 130 min for the whole notebook. Seed-major order, so a slow Kaggle drops seed 1 first. figures.py runs at the end of the grid.
Estimate: local pace was 10-16 steps/s per job on a loaded Mac (hull slowest). Kaggle with 4 jobs on ~4 cores ~5-8 steps/s -> 8000 steps = 17-27 min plus evals (hull n=50 eval ~30 s each, 8 evals) -> ~35 min per hull job; 5 rounds. Expect 90-130 min; the deadline cuts the tail and train.py finalises a cut run (hit_deadline true in its json).
Checked locally: gradcheck PASS; smoke 9/9 arms exit 0 (32-33 wandb keys per run); whole notebook run end to end on a tiny grid (gradcheck and pip stages stubbed to save time/network), exit 0 with out.zip, figs.zip, wandb_offline.zip.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs41-pointer-networks-cpu -p /tmp/pfs41
Files: out.zip (logs/kaggle_*.json, kaggle_summary.md, kaggle_grid_summary.json, gradcheck.*, smoke_*), figs.zip, wandb_offline.zip. Check kaggle_grid_summary.json for failed/skipped first.
Commit into 41_pointer_networks/ on branch paper/41-pointer-networks: logs/*.json, kaggle_summary.md, figures/*.png (not wandb dirs, not *-params.npz except kaggle hull/tsp ptr if wanted). Add JOURNAL entry from kaggle_summary.md.
