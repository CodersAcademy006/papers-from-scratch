# 48 wav2vec 2.0, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs48-wav2vec2-cpu (CPU, internet on, private). Files: pfs48-wav2vec2-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/48-wav2vec2, folder 48_wav2vec2/ (notebook embeds transformer18.py w2v.py data.py pretrain.py downstream.py plot.py test_gradcheck.py run_kaggle.py).
Rebuild after code change (repo root, then patch):
    python tools/make_notebook.py tools/kaggle/queue/48_wav2vec2/pfs48-wav2vec2-cpu.ipynb 48_wav2vec2 "transformer18.py w2v.py data.py pretrain.py downstream.py plot.py test_gradcheck.py run_kaggle.py" 48_wav2vec2 "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE" 120
    python <patch script that adds: BLAS threads 1 + WANDB_CONSOLE=off after pip, gradcheck timeout 1800, wandb sync --yes, ckpt.zip + wandb_offline.zip>
Launch (when allowed): cd tools/kaggle/queue/48_wav2vec2 && kaggle kernels push -p .   (Accelerator None, internet ON; optional secret WANDB_API_KEY, else offline + zipped)

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, 3 loss views, eps sweep, 4 negative controls) -> REAL-data smoke (pretrain 12 steps, downstream with fine-tune, plots) -> full.
Data: Speech Commands v0.02 TEST set tar (112 MB) downloaded by URL inside the notebook (needs internet), speaker-disjoint split 3328 train / 275 val / 1287 test.
Full: (1) pretrain main (alpha 0.1) and pretrain nodiv (alpha 0) in parallel, 2500 steps bs 16, deadline 55% of budget; (2) downstream, 4 parallel procs: main ckpt x seeds 0/1/2 (probe random vs pretrained, fine-tune scratch vs pretrained, n/class 2,5,10,25, 150 ft steps) + nodiv probe-only (3 seeds); (3) plots + tables.
Estimate: Mac step ~0.35 s, Kaggle 3-5x -> pretrain ~45-65 min, downstream ~25-35 min, gradcheck ~6-10 min. Total ~90-115 min, deadline 120. If pretrain hits its deadline before 2500 steps the lr schedule is cut short (noted in logs: summary final step).
Checked locally: gradcheck PASS; smoke exit 0 with wandb offline; the whole notebook ran end to end in a scratch copy with the full stage on --tiny (smoke settings), exit 0, all 4 zips produced. NOT run: a real pretraining on this notebook (Mac forbidden), so no accuracy numbers exist yet.
Pull when COMPLETE: kaggle kernels output srijan1upadhyay/pfs48-wav2vec2-cpu -p /tmp/pfs48 ; unzip out.zip + figs.zip into 48_wav2vec2/ ; check logs/pre_main_summary.json (minutes, final step), down_main_sall_table.md.
Commit logs/*.json *.jsonl *.md, figures/*.png (not wandb, not ckpt), add JOURNAL entry with the tables.
