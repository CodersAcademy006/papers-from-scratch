# 29 StyleGAN, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs29-stylegan-cpu (CPU, internet on, private). Source of truth: branch paper/29-stylegan, folder 29_stylegan/ (embeds layers.py stylegan.py metrics.py figs.py mnist_data.py train.py test_gradcheck.py run_kaggle.py).
Rebuild: make_notebook.py OUT 29_stylegan "<files>" 29_stylegan "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE --seeds 3 --steps 2000" 150, then python patch (threads=1, WANDB_CONSOLE=off, gradcheck timeout 300 s, wandb sync --yes, wandb_offline.zip).
## Launch
    cd tools/kaggle/queue/29_stylegan && kaggle kernels push -p .
Optional secret WANDB_API_KEY (else offline, zipped).
## What it runs
install -> files -> wandb fallback -> gradcheck (float64, eps sweep, 3 negative controls) -> real-MNIST smoke of all 3 variants -> full grid: variants nomap / map / map_mix x seeds 0,1,2, 2000 steps each, batch 32, 3 jobs in parallel (one thread each) -> aggregate (logs/results_table.md, figures/ablation_all.png) -> wandb sync -> zip out.zip, figs.zip, wandb_offline.zip.
Deadline 150 min, checked inside the training loop (a job gets the remaining time as --deadline-sec; jobs only start if >3 min is left; truncated jobs record stopped_by_deadline).
## Estimate (NOT measured on Kaggle)
Mac, unloaded, one process: smoke 6 s, ~0.2-0.5 s/step (varied with load). Kaggle ~3-5x slower: ~35 min per 2000-step job, 3 waves of 3 jobs -> about 100-120 min. If the deadline cuts jobs short, FD at different step counts are not comparable: check `steps` in logs/final_*.json.
## Checked locally
Gradcheck passes; train.py --smoke exits 0 (6 s); notebook cells parse and embedded files match sources. The notebook was NOT run end to end locally (new rule: no local runs beyond gradcheck + 60 s smoke).
## Pull
    kaggle kernels output srijan1upadhyay/pfs29-stylegan-cpu -p /tmp/pfs29
Check logs/driver_summary.json for nonzero rc first.
