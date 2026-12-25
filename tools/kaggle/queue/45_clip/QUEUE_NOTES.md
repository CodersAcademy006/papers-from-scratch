# 45 CLIP, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs45-clip-cpu (CPU, internet on, private). Files: pfs45-clip-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/45-clip, folder 45_clip/ (notebook embeds clip.py run_experiments.py test_gradcheck.py simclr.py layers.py transformer18.py; embedded bytes were checked equal to the branch files).
Rebuild from the repo root after any code change, then re-apply the patches (threads=1, WANDB_CONSOLE=off, stage timeouts, wandb sync + zip) as done for 49/50:
    python tools/make_notebook.py tools/kaggle/queue/45_clip/pfs45-clip-cpu.ipynb 45_clip "clip.py run_experiments.py test_gradcheck.py simclr.py layers.py transformer18.py" 45_clip "test_gradcheck.py" "run_experiments.py --smoke" "run_experiments.py --tag kaggle --steps 700 --batch 128 --configs random,base,fixed_tau,one_template --eval-every 175 --log-every 25 --deadline-min DEADLINE" 120

## Launch (when allowed)
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/45_clip && kaggle kernels push -p .
Optional Kaggle secret WANDB_API_KEY (else offline, zipped). Accelerator None.

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, eps sweep, 5 negative controls, 900 s timeout) -> REAL-data smoke (4 steps, 900 s timeout) -> full: configs random, base, fixed_tau, one_template, 700 steps, batch 128, one seed, linear probe on 50000 train images, zero-shot on 10000 test images, mid evals every 175 steps -> wandb sync -> zips (out.zip logs, figs.zip, wandb_offline.zip).
Deadline 120 min for the whole notebook, checked inside the training loop (each job gets an equal share of the remaining time minus its eval cost); stage timeouts as above, full stage = remaining*60+180 s.
Runtime estimate (NOT measured on an idle machine, the Mac was at load 100+): guess ~2-3 s/step on Kaggle at batch 128, 700 steps = 25-35 min per trained config x 3, plus 4 evals of 3-5 min -> roughly 90-120 min. If it hits the deadline the time cap truncates jobs (cosine schedule is by planned steps) and the summary reports steps_done. Use --steps 500 to stay safely under 100 min.
NOT done: the notebook was not executed end to end locally (rule: no local training). Checked instead: all cells compile, embedded files equal the branch files, gradcheck ran locally (ALL PASS), run_experiments.py --smoke ran locally to exit 0 on real CIFAR-10 (all 4 configs, all code paths, figures written).

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs45-clip-cpu -p /tmp/pfs45
Check first: logs/kaggle_summary.md, logs/gradcheck.json all_pass true. Unzip out.zip and figs.zip into 45_clip/, commit logs/*.json, *.md, figures/*.png (not wandb dirs), fill JOURNAL Entry 3.
