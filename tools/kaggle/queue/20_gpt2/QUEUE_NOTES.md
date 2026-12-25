# pfs20-gpt2-cpu queue notes

Kernel: `srijan1upadhyay/pfs20-gpt2-cpu` (CPU, internet ON, private). Code: branch `paper/20-gpt2`, folder `20_gpt2/`. Issue #15. NOT pushed to Kaggle, NOT run there.
Notebook is self-contained: files embedded (gpt2.py data.py train.py plot.py pipeline.py test_gradcheck.py), WikiText-2 raw downloaded from the HF parquet files (2 URLs, 3 tries each, curl fallback). Needs internet only for that and `pip install wandb matplotlib`.

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/20_gpt2
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs20-gpt2-cpu
Optional: Kaggle secret WANDB_API_KEY for live curves; without it wandb runs offline (run dirs end up in out.zip under logs/wandb, and the last cell runs `wandb sync --yes`).
Kaggle CPU cap: 5 concurrent sessions per account; if srijan1upadhyay is full, change the `id` owner in kernel-metadata.json (other accounts are fine).

## What it runs (each stage has a timeout; whole run has a 180 min deadline)
1. pip install wandb matplotlib (600 s), 2. write embedded files, 3. wandb fallback (offline if no secret)
4. gradcheck: `python test_gradcheck.py` (float64, 36 tensors pre+post LN, eps sweep, 5 negative controls, causal-leakage test with its own negative control, BPE round trip), must PASS or the notebook stops (1500 s, ~1 min)
5. smoke on REAL WikiText-2: `python pipeline.py smoke` (data prep, three runs of 40 steps, every code path incl. sweep, samples, plot; 900 s; ~2 min on the Mac)
6. full: `python pipeline.py full <minutes left> 5000` = data prep once (BPE 768 merges, uni/bigram baselines) then `main` (pre-LN, 1/sqrt(2N) init), `postLN`, `noScaleInit` in parallel, 2 BLAS threads each, 5000 steps of 16 x 128 tokens, val every 250 steps, then ppl-vs-context sweep, per-position loss, samples. LR decay is tied to min(steps, time budget), so a deadline still ends annealed.
7. wandb sync (offline only), 8. zip: out.zip (logs/) and figs.zip (figures/)

Expected runtime: Mac alone ran 4,400 tok/s (0.46 s/step) for one run; three parallel runs on 4 Kaggle cores maybe 0.8-1.5 s/step, so ~70-125 min for 5000 steps. Hard stop at 180 min, then it saves what it has.
wandb: project papers-from-scratch, group 20_gpt2, runs `main`, `postLN`, `noScaleInit`; 23 train keys (every 10 steps) + val_loss/val_ppl/val_bpb (>= 15).

## Pull outputs
    kaggle kernels output srijan1upadhyay/pfs20-gpt2-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/20_gpt2/kaggle_out
    cd 20_gpt2 && unzip -o kaggle_out/out.zip -d . && unzip -o kaggle_out/figs.zip -d .   # gives logs/ and figures/
Offline wandb: `wandb sync 20_gpt2/logs/wandb/offline-run-*` from the Mac (needs wandb login).

## Commit (on branch paper/20-gpt2, one commit per kind of file)
- logs/main.json, postLN.json, noScaleInit.json, train_*.log, samples_*.txt, data_stats.json, gradcheck.log
- figures/training_curves.png, context_length.png, summary.txt
- DO NOT commit logs/params_*.npz, logs/wandb/, kaggle_out/, logs_smoke/, data/
- then fill JOURNAL.md "Results" (full-val ppl and bpb vs unigram 402.9 / 3.359 and bigram 65.0 / 2.337, ppl vs context table, pre vs post LN, scaled vs plain init, samples, whether hypotheses 1-3 held), tick README item 20, push: `git push origin HEAD:paper/20-gpt2`

## Failure guards / what to check first
- Stage 5 "could not download WikiText-2": HF unreachable from Kaggle; fix = attach the parquet as a dataset (copy to data/wt2_train.parquet, data/wt2_validation.parquet).
- `postLN` may print `DIVERGED at step N`: that is a result (recorded as `diverged_at`), not a notebook failure; the run still evaluates its last finite weights.
- If `main` is still above the bigram (ppl 65) at step 2000 (EVAL lines in train_main.log), lr 1e-3 is the suspect: rerun with `pipeline.py full DEADLINE 5000 --lr 5e-4`.
