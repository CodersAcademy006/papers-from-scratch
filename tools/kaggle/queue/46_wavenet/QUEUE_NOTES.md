# 46 WaveNet, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs46-wavenet-cpu (CPU, internet on, private). Files: pfs46-wavenet-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/46-wavenet, folder 46_wavenet/. Notebook embeds wavenet.py data.py train.py test_gradcheck.py figures.py run_kaggle.py.
Rebuild from repo root, then re-apply the cell patches (thread env vars, pip scipy, stage timeouts 300/600/left*60+180, wandb sync 300 s, zips out/figs/samples/wandb_offline):
    python tools/make_notebook.py tools/kaggle/queue/46_wavenet/pfs46-wavenet-cpu.ipynb 46_wavenet "wavenet.py data.py train.py test_gradcheck.py figures.py run_kaggle.py" 46_wavenet "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE --steps 1000 --seeds 2 --parallel 3" 120

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/46_wavenet && kaggle kernels push -p .
Optional secret WANDB_API_KEY (else offline, zipped). Accelerator None.

## What it runs
pip (wandb matplotlib scipy) -> embed files -> wandb fallback -> gradcheck (float64, eps sweep, 3 negative controls, causality, RF, fast vs slow) -> REAL-data smoke (downloads the 112 MB Speech Commands test set from storage.googleapis.com, 6 steps x 3 arms, figures, wavs; smoke outputs are deleted afterwards) -> full: 2 rounds of 3 parallel jobs (arms dilated2, undilated, dilated1; seed 0 then seed 1), 1000 steps each, per-job --deadline_min from the remaining budget -> figures.py (curves, arm bars with count baselines, fast vs slow timing, spectrograms, wavs) -> wandb sync -> zips.
Estimate: the Mac ran 0.55 s/step for B=2, T=1536 (two jobs sharing the Mac, before the rule change). Kaggle 3-5x slower with 3 jobs on 4 vCPU gives about 2-3 s/step, so 1000 steps = 35-50 min per round, about 80-100 min total. Whole-notebook deadline 120 min. Jobs cut by the deadline still save and are flagged `stopped: deadline` (their cosine lr will be incomplete; say so in the journal).

## Checked locally (Mac, one process, one thread)
Gradcheck full pass; real-data smoke 13 s exit 0 for all three arms plus figures.py; every notebook code cell compiles; embedded files decode byte-identical to the sources. NOT run: the notebook end to end (stage timeouts, wandb sync, zips), because of the Kaggle-only rule.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs46-wavenet-cpu -p /tmp/pfs46
Files: out.zip (logs: *.json, *.npz, gradcheck, results.json, results_table.md), figs.zip, samples.zip (wavs), wandb_offline.zip. Check logs/gradcheck.json all_passed, and each run's `stopped` and `steps_done`.
Commit into 46_wavenet/ (logs, figures, samples; not wandb dirs; .npz are gitignored), add a JOURNAL entry with results_table.md, then push the branch paper/46-wavenet.
