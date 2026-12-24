# 33 Neural style transfer, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs33-neural-style-cpu (CPU, internet on, private). Source: branch paper/33-style-transfer, folder 33_neural_style_transfer/.
Embedded files: vgg.py nst.py run_experiments.py figures.py test_gradcheck.py. The 80 MB Keras VGG19 h5 and 3 Wikimedia images are downloaded inside the notebook; h5py is pip installed for the one-time h5 -> npz conversion.
Rebuild (from the paper folder), then patch (BLAS env=1, h5py install, figures cell, wandb zip; the notebook in this folder is already patched and dry-run):
    python tools/make_notebook.py OUT.ipynb 33_neural_style_transfer "vgg.py nst.py run_experiments.py figures.py test_gradcheck.py" 33_neural_style_transfer "test_gradcheck.py" "run_experiments.py --mode smoke --jobs 1 --deadline-min 15" "run_experiments.py --mode full --deadline-min DEADLINE --jobs 3" 110

Launch: cd tools/kaggle/queue/33_neural_style_transfer && kaggle kernels push -p .
Stages: install -> files -> wandb fallback -> gradcheck (timeout 1800 s) -> REAL-data smoke (6 runs, 48 px, 12 evals) -> full grid (14 runs, 224 px, 300 evals, 3 jobs in parallel, deadline 110 min checked inside the optimiser loop) -> figures.py full -> wandb sync + zips.
Estimate: gradcheck 3-10 min, smoke 2-4 min, full ~35-55 min (Mac idle about 0.12 s/eval at 128 px, about 0.4 s at 224 px, Kaggle 3-5x slower, 300 evals = 6-10 min per job, 14 jobs over 3 slots). Whole notebook ~45-75 min.
Dry-run verified locally: whole notebook executed end to end with gradcheck stubbed and smoke/full cut to one 32 px run each (exit 0; out.zip, figs.zip, wandb_offline.zip produced). The real gradcheck (PASS) and the real 6-run smoke (exit 0) were run separately.
Pull: kaggle kernels output srijan1upadhyay/pfs33-neural-style-cpu -p /tmp/pfs33. out.zip -> logs/, figs.zip -> figures/ (files named full_*.json, out_full_*.png, full_*.png). Check logs/driver_full.json for rc != 0 and logs/full_results_table.md. Then fill JOURNAL Entry 5, commit logs and figures (not wandb dirs).
