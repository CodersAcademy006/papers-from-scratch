# Queue notes: 37_alphazero (AlphaZero on Connect-4, CPU)

Not launched. Account srijan1upadhyay (CPU session cap is 5, check `kaggle kernels list --mine` first; any account works, change the id in kernel-metadata.json).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/37_alphazero
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs37-alphazero-cpu

## What runs (each stage has a timeout, the whole notebook has a 110 min deadline)
install (wandb matplotlib, 600s) -> write embedded files -> wandb fallback (offline unless a WANDB_API_KEY Kaggle secret exists)
-> `run_tests.py` (1500s: MCTS backup/forced-win tests, rules vs naive reference, float64 gradcheck + eps sweep + negative controls)
-> REAL smoke `run_experiments.py --smoke` (900s, all 4 configs, self-play, train, 3 baselines, Elo, wandb, figures)
-> full: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 run_experiments.py --tag kaggle --seeds 2 --seed0 100 --jobs 4 --iters 20 --games 20 --steps 120 --eval-games 16 --eval-every 2 --anchor-games 30 --job-min 45 --deadline-min <left>`
-> wandb sync (only if offline) -> zip.
8 jobs (4 configs: sims25 / sims50 / sims100 / sims50_nonoise x seeds 100, 101), 4 in parallel. The deadline is checked inside the self-play search loop, the train loop and every eval game; a job stops at 45 min or the global deadline and still writes its json (curves truncate to the common length). Eval matches cut short by the deadline are dropped, not logged.

## Runtime
Local reference (loaded Mac, load ~35, 4 jobs in parallel): iteration of 16 games + 8 eval games = 20 s (sims25), 30 s (sims50), 40-60 s (sims100). Kaggle CPU is 3-5x slower, so sims100 will probably stop on the 45 min cap before iteration 20 and sims25/50 finish; that is expected, not a failure. The whole notebook was executed locally end to end with the full run shrunk (2 configs, 3 iterations): all rc 0, the wandb sync stage needs a login so it is a no-op offline.
Needs internet ON (pip install only; no dataset).

## Outputs to pull
    kaggle kernels output srijan1upadhyay/pfs37-alphazero-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/37_alphazero/kaggle_out
Files: out.zip (logs/), figs.zip (figures/), wandb_offline.zip (only when wandb ran offline).

## What to commit (branch paper/37-alphazero, issue #32)
    cd 37_alphazero/kaggle_out && unzip -o out.zip -d . && unzip -o figs.zip -d .
    copy logs/kaggle_*.json, kaggle_summary.md, kaggle_anchors.json, kaggle_results.json (and gradcheck.json as gradcheck_kaggle.json) into 37_alphazero/logs/
    copy figures/kaggle_*.png into 37_alphazero/figures/
Add JOURNAL Entry 5 with kaggle_summary.md (mean over seeds 100-101, last-3-eval average) next to the local table. Do not commit kaggle_out/, smoke_* files or the zips.

## Rebuild the notebook
    python tools/make_notebook.py tools/kaggle/queue/37_alphazero/pfs37-alphazero-cpu.ipynb 37_alphazero "connect4.py nn.py mcts.py players.py run_experiments.py figures.py test_connect4.py test_mcts.py test_gradcheck.py run_tests.py" 37_alphazero "run_tests.py" "run_experiments.py --smoke" "<full command above with --deadline-min DEADLINE>" 110
then in the notebook JSON prefix the full-run command with the three thread env vars (make_notebook does not add them) and change the last cell's `wandb sync --sync-all` (removed in current wandb) to `wandb sync --yes` plus a zip of the wandb dir.
