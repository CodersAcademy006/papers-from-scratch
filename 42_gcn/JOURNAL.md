# 42 - Semi-Supervised Classification with Graph Convolutional Networks

Kipf & Welling, ICLR 2017, arXiv 1609.02907. Category I (memory / graph / structured). Issue #37.
Paper PDF is local only (gitignored). Everything in `gcn.py` is numpy with a hand-written backward; scipy is used only to unpickle the Planetoid files and to hold the sparse matrices.

---

## Entry 1 - What the paper says and what I built (2026-12-24)

Layer (Eq. 9, no bias): `H' = relu(A_hat @ dropout(H) @ W)` with `A_hat = D~^-1/2 (A+I) D~^-1/2`.
Two layers, softmax on the last, cross entropy on the 140 labelled nodes, L2 5e-4 on the first layer only, dropout 0.5 on the input of every layer, 16 hidden units, Glorot init, row-normalised features, Adam lr 0.01, 200 epochs, early stopping window 10 on validation loss.

Backward, by hand, per layer (`Z = A P`, `P = Hd W`): `dP = A^T dZ`, `dW = Hd^T dP`, `dHd = dP W^T`, then multiply by the dropout mask and by the relu mask of the layer below. The L2 term adds `l2 * W0`.
Note `A_hat` is symmetric, so a missing transpose would not show in the gradient check. I kept `.T` in the code for that reason.

Data: Planetoid Cora from the public `kimiyoung/planetoid` raw files, downloaded inside `load_cora` (3 retries, certifi if present, restricted unpickler that only allows numpy/scipy/collections classes). Result: 2708 nodes, 5278 undirected edges (the paper's Table 1 says 5429, that count has duplicate and directed entries), 1433 features, 7 classes, split 140 / 500 / 1000, no isolated nodes.
Input dropout is applied only to nonzero feature entries (zeros stay zero), the same as Kipf's sparse dropout. This is distribution-identical to dense dropout and 15x faster, 4 s per run.

Propagation variants for the ablation (names as in the paper's Table 3):
- `renorm` Eq. 8, the GCN.
- `ipa` `I + D^-1/2 A D^-1/2`, Eq. 7 without the renormalisation trick (eigenvalues up to 2).
- `sym` `D^-1/2 A D^-1/2`, no self loop ("1st-order term only").
- `raw` plain `A`, no normalisation at all (my addition, not in the paper).
- `mlp` `A = I`, so no graph.
Depth ablation uses the same recipe with 1 to 4 layers (hidden 16, dropout on every layer input, no residual connections; the paper's Appendix B adds residuals for deeper nets, I did not).

## Entry 2 - Gradcheck (float64, real Cora) (2026-12-24)

`test_gradcheck.py`, log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`.
All 16 configs pass (depth 1-4, renorm/ipa/sym/raw/mlp, plus dropout 0.5 with the masks frozen by re-seeding the rng before every forward). Median relative error 5e-10 to 4e-8, max 2.4e-6.

Two things went wrong on the way and both were the check, not the backward:
1. First try used a single eps = 1e-5 and failed 8 of 16 configs with max error ~1e-5. Cause: gradients of some entries are ~1e-6 and the loss is ~2, so float64 rounding (1e-16 / 1e-5 / grad) is already ~1e-5 relative. Moved to eps 1e-4 and kept an absolute floor of 1e-6 in the denominator.
2. At eps 1e-4 a few entries still showed relative error 3e-3 to 1.0, only for configs with relu. Cause: the perturbation moves a hidden pre-activation across 0 (the pre-activations are ~1e-3 on Cora with row-normalised features), so the central difference straddles the relu kink. Fix: each entry is tried at eps 1e-4, 1e-5, 1e-6 and the best error counts. This is only safe because a real bug does not shrink with eps, which the next experiment shows.

### Noise vs bug: eps sweep
Depth 2, renorm, 15 entries of W0, eps from 1e-1 to 1e-12, median relative error (figure left panel):

| eps | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 | 1e-11 | 1e-12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| correct | 2e-2 | 4e-10 | 2e-9 | 3e-8 | 2e-7 | 1e-6 | 3e-5 | 2e-4 | 2e-3 | 2e-2 | 2e-1 | 1 |
| no L2 grad | 1.6e-1 | 1.4e-1 | flat 1.4e-1 | | | | | | | | 5.7e-1 | 1 |
| gradient x1.01 | 2.8e-2 | 5.0e-3 | flat 5.0e-3 | | | | | | | | 2e-1 | 1 |
| no relu mask | 2.9e-1 | 3.2e-1 | flat 3.2e-1 | | | | | | | | 4.5e-1 | 1 |

Correct backward: a V shape, truncation error at large eps, float rounding at small eps, bottom at 4e-10 (eps 1e-2). Each injected bug sits on a flat floor that eps does not move, even a 1 percent scaling (floor 5e-3). Verdict rule in the test: correct must dip below 1e-7, every bug must stay above 1e-4. All pass.

## Entry 3 - Local run, 10 seeds (2026-12-24)

`python run_experiments.py --seeds 10 --tag local` (WANDB_MODE=offline), 4.8 min on the M-series Mac CPU. Raw per-run logs `logs/local_<cfg>_s<seed>.json` (per-epoch curves), aggregate `logs/local_results.json`, table `logs/local_summary.md`, stdout `logs/local_run.log`. Figures `figures/local_ablations.png`, `local_curves.png`, `local_seed_spread.png`.
Test accuracy is measured on the 1000 test nodes at the epoch training stopped (like Kipf's code, no weight restore). Mean and std over seeds 0-9 (init and dropout masks change, the split is fixed):

| config | test % mean | std | min | max | paper (Table 3, Cora) | epoch stopped |
|---|---|---|---|---|---|---|
| GCN 2-layer renorm | **81.67** | 0.59 | 81.0 | 82.8 | 81.5 | 199.8 |
| 1 layer | 72.78 | 0.30 | 72.5 | 73.3 | - | 200 |
| 3 layers | 79.35 | 1.41 | 76.6 | 81.1 | - | 103 |
| 4 layers | 77.04 | 1.09 | 74.5 | 78.5 | - | 78 |
| I + D^-1/2 A D^-1/2 (no renorm) | 79.28 | 0.92 | 77.6 | 80.1 | 79.2 | 129 |
| D^-1/2 A D^-1/2 (no self loop) | 80.64 | 0.31 | 80.1 | 81.1 | 80.5 | 200 |
| A (no norm) | 74.71 | 0.84 | 73.4 | 76.5 | - | 42 |
| MLP (A = I) | 56.07 | 0.98 | 54.7 | 57.9 | 55.1 | 196 |

Reading:
- The headline reproduces: 81.7 +- 0.6 against the paper's 81.5. Every seed is between 81.0 and 82.8.
- Three of the paper's Table 3 rows reproduce within 1 point (79.3 vs 79.2, 80.6 vs 80.5, 56.1 vs 55.1). The ordering is the same: renorm > 1st-order term only > Eq. 7 without renorm >> MLP.
- Dropping normalisation (`A`) costs 7 points and early stopping fires at epoch 42, the loss is dominated by high-degree nodes so training is unstable. The eigenvalue range of `I + D^-1/2 A D^-1/2` (up to 2) shows up as a milder version of the same thing (-2.4 points, higher seed spread).
- Depth: 1 layer reaches only 72.8 because the receptive field is one hop. 2 layers is best. 3 and 4 layers lose 2.3 and 4.6 points and get noisier. With 140 labels and no residual connections this matches the paper's Appendix B (Fig. 5), where Cora peaks at 2-3 layers and falls beyond. Early stopping fires earlier for deeper nets, they overfit the 140 labels sooner.
- The 2-layer run never early-stops in most seeds (mean stop epoch 199.8), so the 200 epoch cap decides.

Deviations from the paper: the paper's Table 3 averages 100 runs, I use 10. Hidden size, dropout, L2 are taken from the paper, not tuned here. Kipf's code uses a slightly different early-stopping rule (current val loss above the mean of the last 10) than the paper's text (no decrease for 10 epochs); I followed the text. No t-SNE figure (paper Fig. 1) and no Citeseer/Pubmed/NELL.

wandb (project papers-from-scratch, group 42_gcn, offline, run files under `42_gcn/wandb/`, gitignored): 19 distinct keys per run: epoch, train_loss, train_ce, l2_term, train_acc, val_loss, val_acc, test_acc, grad_norm_w0, grad_norm_wlast, w_norm_w0, w_norm_wlast, update_ratio_w0, hidden_act_mean, hidden_frac_zero, logit_std, epoch_time_s, w0_hist, wlast_hist; plus a summary run with the ablation table.

## Entry 4 - Kaggle notebook (2026-12-24)

Self-contained CPU notebook, 10 fresh seeds (100-109), built with `tools/make_notebook.py`, queued at `tools/kaggle/queue/42_gcn/` (not launched). The local run already answers the question, the Kaggle run is a second machine and 10 more seeds. Every cell of the notebook was executed locally against a temp dir (gradcheck, real-data smoke, shrunk full run, zips) before handing over.
