# 22_lora Kaggle CPU run

Kernel: srijan1upadhyay/pfs22-lora-cpu (private, CPU, internet on). Self-contained: lora.py, mnist_data.py, test_gradcheck.py, run_experiment.py are embedded in the .ipynb; MNIST is downloaded inside (two mirrors via curl). Needs one free CPU session slot (account cap is 5).

## Launch
    cd /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/tools/kaggle/queue/22_lora
    kaggle kernels push -p .
    kaggle kernels status srijan1upadhyay/pfs22-lora-cpu

Optional: add Kaggle secret WANDB_API_KEY for live curves; without it wandb runs offline and the last cell runs `wandb sync --sync-all`.

## What the notebook runs (all via run_experiment.py)
1. pip install wandb matplotlib (600 s timeout)
2. gradcheck (`test_gradcheck.py`, 1500 s cap, notebook asserts rc 0)
3. smoke on REAL MNIST (`--mode smoke --deadline 10`, 900 s cap, wandb group 22_lora_smoke)
4. full run: `python run_experiment.py --mode full --deadline <120 minus elapsed>`; stage cap = deadline + 10 min; every run checks the deadline and the script saves partial results + figures if it hits
5. wandb sync, zip logs -> out.zip, figures -> figs.zip

## Runtime
Estimate 25-45 min on Kaggle CPU (about 150 adapt runs of 10-20 s each: lr sweep 30, main 30, ablation 9, size sweep 60, plus 8-epoch pretrain about 1-2 min). 120 min deadline is a hard stop. Smoke path was executed end to end locally from the notebook's own code cells (gradcheck PASS, smoke DONE, zip made; full cell run with --mode smoke substituted).

## Pull after it finishes
    kaggle kernels output srijan1upadhyay/pfs22-lora-cpu -p /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/22_lora/kaggle_out
    unzip out.zip and figs.zip; if wandb was offline and the on-Kaggle sync failed, run `wandb sync` on the wandb/offline-run-* dirs.

## Commit (branch paper/22-lora)
- 22_lora/logs/results_full.json, results_full.md, gradcheck.log
- 22_lora/figures/*_full.png (params_vs_acc, curves, delta_spectrum, data_sweep, ablation)
- JOURNAL.md Entry 4: fill from results_full.md (shifted test acc per arm, params, merge max logit diff and infer ms, ablations, N sweep, lr sweep) + wandb URL
- README: tick the 22 LoRA box only after that
- If the log says PARTIAL (deadline hit), say so in the journal; results_full.json holds what finished.

## Expected shape (local pre-check, not a result)
Zero-shot rotated acc about 0.12; last-layer and full finetune high (0.93-0.96 val); LoRA r=4 about 0.88 at lr 1e-2; lr 3e-2 diverges for LoRA at alpha 16 (lr sweep picks on the val split). Merge logit diff about 1e-14 (float64).
