# 14 LSTM, embedded Reber grammar, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs14-lstm-reber-cpu (CPU, internet on, private). Source of truth: branch paper/14-lstm-fix, folder 14_lstm/ (notebook embeds lstm.py reber.py run_experiment.py test_gradcheck.py).
Rebuild: python tools/make_notebook.py tools/kaggle/queue/14_lstm_reber/pfs14-lstm-reber-cpu.ipynb 14_lstm "lstm.py reber.py run_experiment.py test_gradcheck.py" 14_lstm "test_gradcheck.py" "run_experiment.py --smoke" "run_experiment.py --deadline DEADLINE" 100 , then re-apply the patches (thread env vars, WANDB_CONSOLE off, stage timeouts 300/600/left*60+180, gradcheck log tee, wandb sync --yes wandb/offline-run-*, wandb_offline.zip).

## Launch (when allowed)
    cd tools/kaggle/queue/14_lstm_reber && kaggle kernels push -p .

## What it runs
gradcheck (float64, eps sweep, 3 negative controls, rtrl==BPTT) -> smoke (2 trials x 3000 seqs, real Reber strings from the paper's grammar) -> 18 trials (4x1 and 3x2 blocks, lr 0.1/0.2/0.5, 3 seeds, <=150k sequences each, 4 worker processes) -> wandb sync -> zips.
Estimate: Mac ~1000 seq/s per process; Kaggle ~3-5x slower -> up to ~8 min per trial, 18 trials / 4 workers -> about 40 min, hard deadline 100 min.
Dry-run: whole notebook executed locally on a scratch copy with PFS_MAX_SEQ=1000 (env override of the sequence cap), exit 0, all stages rc 0, 19 wandb keys per row.
Caveat: solving is seed dependent locally (3x2 lr 0.5: seeds 1 and 3 reached the T/P symbol at 1.0, seeds 0 and 2 did not by 55k sequences), so expect a success rate below the paper's 97-100 percent; report it as measured.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs14-lstm-reber-cpu -p /tmp/pfs14
Check logs/gradcheck.log PASS, logs/results.json solved_at per trial. Commit logs and figures to 14_lstm/, add a journal entry, then tick README.
