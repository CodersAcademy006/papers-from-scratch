# pfs19-bert-cpu queue notes

Kernel: `srijan1upadhyay/pfs19-bert-cpu` (CPU, internet ON, private). Code: branch `paper/19-bert`, folder `19_bert/`. Issue #14.
Notebook is self-contained: files embedded (bert.py data.py train.py plot.py pipeline.py test_gradcheck.py), WikiText-2 raw downloaded from the HF parquet files (2 URLs, 3 tries each, curl fallback). Needs internet only for that and `pip install wandb matplotlib`.

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/19_bert
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs19-bert-cpu
Optional: add Kaggle secret WANDB_API_KEY to the kernel for live curves; without it wandb runs offline (the offline run dirs are zipped into out.zip under logs/wandb).
Kaggle CPU cap: 5 concurrent sessions per account (yolo + 4 gan fill srijan1upadhyay); push from another account or wait for a slot (if so, change the `id` owner in kernel-metadata.json).

## What it runs (stages, each with a timeout; whole run has a 210 min deadline)
1. pip install wandb matplotlib (600 s)
2. write embedded files, 3. wandb fallback (offline if no secret)
4. gradcheck: `python test_gradcheck.py` (float64, all 46 tensors + eps sweep + 3 negative controls), must PASS or the notebook stops (1500 s, takes ~2 min)
5. smoke on REAL WikiText-2: `python pipeline.py smoke` (both runs, 40 steps, every code path incl. plot; stops the notebook on failure; 900 s)
6. full: `python pipeline.py full <minutes left> 3000` = `main` (MLM+NSP) and `noNSP` ablation in parallel, 2 BLAS threads each, 3000 steps of batch 64, bs 64 x <=64 tokens, val every 250 steps on 1000 fixed masked val pairs. LR decay is tied to min(steps, time budget), so the deadline still ends with an annealed lr.
7. wandb sync (only if offline; will fail harmlessly without a login), 8. zip: out.zip (logs/) and figs.zip (figures/)

Exact full command (inside the notebook): `python pipeline.py full DEADLINE 3000` with DEADLINE = 210 - minutes already used.
Expected runtime: unknown speed on Kaggle (Mac measurement at load 35 was 4.5 s/step, useless). Estimate 1.5-3 s/step per run with 2 threads each, so 75-150 min for 3000 steps; hard cap 210 min total wall, then the run ends itself and saves. Total notebook <= ~3.6 h.
wandb: project papers-from-scratch, group 19_bert, runs `main` and `noNSP`, 21 train keys + 8 val keys (>= 15).

## Pull outputs
    kaggle kernels output srijan1upadhyay/pfs19-bert-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/19_bert/kaggle_out
    cd 19_bert && unzip -o kaggle_out/out.zip -d . && unzip -o kaggle_out/figs.zip -d .   # gives logs/ and figures/
Offline wandb: `wandb sync 19_bert/logs/wandb/offline-run-*` from the Mac (needs wandb login).

## Commit (on branch paper/19-bert, one commit per kind of file)
- 19_bert/logs/main.json, noNSP.json, train_main.log, train_noNSP.log, gradcheck.log, attn_*.npz (small)
- 19_bert/figures/training_curves.png, attention_main.png, attention_noNSP.png, summary.txt
- DO NOT commit logs/params_*.npz (7.5 MB each), logs/wandb/, kaggle_out/
- then fill JOURNAL.md Entry 3 (final val ppl / acc vs unigram baseline 668 ppl / 0.078 acc, NSP acc, noNSP comparison, curves) and push: `git push origin HEAD:paper/19-bert`

## Failure guards / what to check first
- Stage 5 fails with "could not download WikiText-2": HF unreachable from Kaggle; fix = attach the parquet as a dataset (copy to data/wt2_train.parquet, data/wt2_validation.parquet).
- If main val_mlm_acc is still ~unigram (0.078) at step 1000 (check train_main.log EVAL lines), lr 7e-4 is the suspect: rerun with `pipeline.py full DEADLINE 3000 --lr 3e-4`.
