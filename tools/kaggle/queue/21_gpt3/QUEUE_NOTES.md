# Queue notes: 21_gpt3 (GPT-3 size ladder + banded attention + ICL probes, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/21_gpt3
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs21-gpt3-cpu

## What runs (each stage has a timeout, whole run has a 140 min deadline, worst case about 150 min)
install -> write embedded files -> wandb offline unless a WANDB_API_KEY secret exists -> float64 gradcheck `test_gradcheck.py` (1500s, about 1 min locally)
-> REAL-data smoke `pipeline.py smokeq` (900s, xxs/xs/s, 40 steps each, ICL + fit + figures) -> `pipeline.py full <left> 2000`
-> wandb sync (if offline) -> zip. BLAS threads forced to 1 (notebook env cell and per job).

The full stage is 14 single-thread jobs, 4 at a time, longest first: sizes xxs/xs/s/m/l x {alt, dense} seed 0 (2000 steps x 16 x 128 = 4.1M tokens each) + seeds 1, 2 of alt for xxs and xs.
Each job gets (time left to the global deadline - 4 min) as `--deadline`; train.py reserves 12 min of that for the final eval + ICL and checks the time INSIDE the training loop.
A job cut short by the deadline is flagged `stopped_early` and excluded from the fit.

## Runtime estimate
Mac, one thread, alone: l about 4.4k tokens/s. Kaggle is 3-5x slower: l about 1.1k tokens/s -> 4.1M tokens = about 62 min plus ICL. Total CPU about 280 min over 4 workers = about 70-80 min wall. If Kaggle gives fewer than 4 cores, the later jobs (the small ones) hit the deadline first; check `stopped_early` in logs/*.json.
The local smoke (14 jobs) took 13 min on a Mac at load average 48, so the 900s smoke timeout is only safe for `smokeq`, which is what the notebook runs.

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs21-gpt3-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/21_gpt3/kaggle_out
Files: out.zip (logs/ with one json per run, ladder_fit.json, wandb/), figs.zip (figures/: scaling_law.png, alt_vs_dense.png, icl.png, summary.md), wandb_offline.zip if offline.

## What to commit (branch paper/21-gpt3, issue #16)
    cd 21_gpt3/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/*.json (not params_*.npz, not wandb/), logs/train_*.log, logs/gradcheck.log into 21_gpt3/logs/ and figures/* into 21_gpt3/figures/
Then add JOURNAL Entry 6 with the real numbers (read figures/summary.md; apply the claim rule of Entry 5), `wandb sync` the offline runs, tick the README box only then.
