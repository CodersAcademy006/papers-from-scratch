# 40 Neural Turing Machines, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs40-ntm-cpu (CPU, internet on, private). Source of truth: branch paper/40-ntm, folder 40_neural_turing_machine/ (notebook embeds ntm.py tasks.py run_experiment.py figures.py test_gradcheck.py run_full.py).
Rebuild after a code change (repo root), then re-apply the patches (BLAS threads=1 + WANDB_CONSOLE=off + cpus print in cell 1, gradcheck timeout 300, smoke 600, full timeout left*60+180, wandb sync --yes + wandb_offline.zip in the last cell):
    python tools/make_notebook.py tools/kaggle/queue/40_neural_turing_machine/pfs40-ntm-cpu.ipynb 40_neural_turing_machine "ntm.py tasks.py run_experiment.py figures.py test_gradcheck.py run_full.py" 40_neural_turing_machine "test_gradcheck.py" "run_experiment.py --smoke" "run_full.py DEADLINE" 120

## Launch
    cd tools/kaggle/queue/40_neural_turing_machine && kaggle kernels push -p .
Optional Kaggle secret WANDB_API_KEY (else offline, zipped). Accelerator None.

## What runs
install -> files -> wandb fallback -> gradcheck (float64, eps sweep, 3 negative controls) -> smoke (all 3 tasks x 3 models, tiny sizes, wandb, figures) -> run_full.py: copy (T 1..20, 8000 it, 50% of the time), repeat copy (T,R 1..5, 6000 it, 25%), assoc recall (2..6 items, 6000 it, 25%); models ntm_lstm ntm_ff lstm lstm256, 4 processes, 1 seed. Deadline 120 min, checked inside the training loop; a run that hits it keeps its partial iters (iters_done in the json) and still does the generalisation sweep. Then figures, zips.
Estimate: the local copy trial (T<=10, NTM-LSTM) took 0.18 s/iter under heavy Mac load (12 min for 4000). T<=20 doubles the sequence length and Kaggle is 3-5x slower, so copy at 8000 iters will probably hit its slice and stop early. Expect ~120 min total (the deadline).
Dry run: the whole notebook executed locally with --tiny, exit 0, 74 s (gradcheck + smoke + tiny full + figures + wandb sync + zips). That dry run synced the tiny smoke_/kaggle_ runs to the user's wandb project (throw-away runs).
Caveat: one seed only; check iters_done in every json.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs40-ntm-cpu -p /tmp/pfs40
out.zip (logs), figs.zip (figures), wandb_offline.zip. Unzip into 40_neural_turing_machine/ (tag kaggle), commit logs/kaggle_*.json + *_table.md + figures/kaggle_*, fill Entry 4 of JOURNAL.md, push with git push origin HEAD:paper/40-ntm.
