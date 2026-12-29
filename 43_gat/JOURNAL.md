# 43 - Graph Attention Networks

Velickovic et al., ICLR 2018, arXiv 1710.10903. Category I (memory / graph / structured). Issue #38.
Paper PDF is local only (gitignored). `gat.py` is numpy with a hand-written backward; scipy only unpickles the Planetoid files and holds the sparse input matrix.

---

## Entry 1 - What the paper says and what I built (2026-12-24)

Layer (Eq. 1-4): `z_ij = LeakyReLU_0.2(a_dst . W h_i + a_src . W h_j)` over j in N(i) + {i}, `alpha_ij = softmax_j z_ij`, `h_i' = ELU(concat_k sum_j alpha_ij W h_j)`.
Two layers: 8 heads x 8 features (concat, ELU), then 1 head with C outputs. Dropout 0.6 on both layer inputs and on the normalised attention coefficients, L2 5e-4, Glorot, Adam 0.005, early stopping patience 100 on val loss and val accuracy.

Implementation: edges as arrays sorted by destination (self loops added), softmax as a segment op with `reduceat`, no dense N x N matrix. Backward by hand: `dalpha_d = <dOut_dst, Wh_src>`, mask by the dropout mask, softmax backward `alpha * (dalpha - sum_j alpha_j dalpha_j)` per destination segment, LeakyReLU mask, scatter to `s_dst` / `s_src`, then `da`, `dWh`, `dW = Xd^T dWh`, `dXd = dWh W^T` times the input mask, ELU' on the way down.
`mode` swaps only the coefficients so the ablation changes nothing else: `gat` (learned), `uniform` (1/deg_i, the paper's "const attention"), `gcn` (1/sqrt(d_i d_j), Kipf's renormalised matrix) with the same 8x8 layers and the same dropout recipe.

Choices and deviations (all stated, none tuned):
- Early stopping as in the authors' code: patience counter resets when val acc or val loss improves, checkpoint when both improve, test accuracy reported with the checkpoint restored. Epoch cap 1000 (the original allows 100000). The 1-head x 8 model hit the cap in most seeds.
- L2 on W and attention vectors, not biases (as the original code). Biases added to both layers (the paper's equations have none).
- The authors' code also applies dropout to the transformed features; I followed the paper text (layer inputs + attention only).
- Input dropout only on nonzero feature entries (same trick as in 42, distribution-identical, much faster).
- Data: Planetoid Cora (2708 nodes, 5278 undirected edges, 140/500/1000) and Citeseer (3327 nodes incl. 15 zero-padded isolated test ids, 4552 edges, 120/500/1000), downloaded in `load_planetoid`.
- numpy 2 + macOS Accelerate emits spurious "divide by zero in matmul" warnings on finite matmuls; filtered in `gat.py`. All results are finite and the gradcheck passes.

## Entry 2 - Gradcheck (float64, real Cora) (2026-12-24)

`test_gradcheck.py`, log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`.
8 configs (gat K=8/K=1, uniform, gcn, each with and without dropout 0.6 using frozen masks), 8 sampled entries of every parameter tensor (W, a_src, a_dst, bias, both layers). All pass: median relative error 3e-9, max 2e-6 (a first-layer W entry at a LeakyReLU kink, fixed by best-of-eps), no first-try surprises in the backward itself.
Check design, as in 42: central difference with eps in (1e-4, 1e-5, 1e-6), best-of per entry, abs floor 1e-6 in the denominator.

### Noise vs bug: eps sweep
8 heads, gat, no dropout, entries of a_dst1 and W1, eps 1e-1 to 1e-12, median relative error. Correct backward: V shape, minimum 7e-9. Injected bugs sit on a floor eps does not move:

| variant | min over eps | floor |
|---|---|---|
| correct | 7e-9 | V shape (4.6e-5 at eps 0.1, 7e-9 at 1e-3, back up to 1 at 1e-12) |
| no softmax term in backward | 3.2e-3 | flat 3.7e-3 |
| LeakyReLU slope 1 on negative side | 6.2e-4 | flat 7.2e-4 |
| ELU' forgotten | 1.2e-5 | shallow, 1.5e-5 |
| no L2 gradient | 0.96 | flat 1.0 |
| gradient x1.01 | 2.3e-3 | flat 2.5e-3 |

The ELU' bug is the weakest signal: Cora hidden pre-activations are ~1e-3, so ELU' = exp(x) is ~1 almost everywhere and forgetting it costs only 1e-5. Still 1700x above the correct minimum. The verdict rule: correct < 1e-7, every bug > max(1e-6, 100 x correct min). My first rule (bug > 1e-4) failed on this one bug and I loosened it to the relative form rather than hide it.

## Entry 3 - Local runs, PARTIAL (2026-12-24)

`python run_experiments.py --seeds 10 --tag local`, split over 3 processes on the Mac, WANDB_MODE=offline. I was told to stop and ship before it finished, so the run was killed at 64 of 80 runs. Per-config n is in the table, nothing was filled in. Raw per-run logs `logs/local_<cfg>_s<seed>.json` (per-epoch curves + attention stats), attention coefficients of seed 0 `logs/local_<cfg>_s0_attn.npz`, table `logs/local_summary.md`, aggregate `logs/local_results.json`, stdout `logs/local_run_{a,b,c}.log`. Figures `figures/local_ablations.png`, `local_curves.png`, `local_seed_spread.png`, `local_attention_cora.png`, `local_attention_citeseer.png`.
Test accuracy with the best checkpoint restored; seeds 0-9 (init and dropout masks change, split fixed):

| config | dataset | n | test % mean | std | min | max | paper |
|---|---|---|---|---|---|---|---|
| GAT 8x8 | Cora | 10 | 82.87 | 0.64 | 81.5 | 83.5 | 83.0 +- 0.7 |
| uniform 1/deg 8x8 | Cora | 9 | 82.56 | 0.39 | 82.0 | 83.1 | - |
| GCN weights 8x8 | Cora | 9 | 83.11 | 0.44 | 82.6 | 84.0 | GCN-64: 81.4 +- 0.5 |
| GAT 1 head x 8 | Cora | 10 | 82.48 | 0.61 | 81.0 | 83.2 | - |
| GAT 1 head x 64 | Cora | 8 | 82.90 | 0.64 | 81.5 | 83.7 | - |
| GAT 8x8 | Citeseer | 6 | 71.65 | 0.97 | 70.6 | 73.1 | 72.5 +- 0.7 |
| uniform 1/deg 8x8 | Citeseer | 6 | 71.80 | 0.85 | 70.6 | 72.8 | - |
| GCN weights 8x8 | Citeseer | 6 | 72.30 | 0.78 | 71.1 | 73.5 | GCN-64: 70.9 +- 0.5 |

Reading:
- GAT reproduces the headline on Cora (82.9 vs 83.0) and is within one std on Citeseer (71.7 vs 72.5, only 6 seeds).
- The ablation does not show an attention gain. Uniform and GCN-weight neighbourhood averaging with the same 8x8 architecture and the same 0.6 dropouts reach 82.6 and 83.1, inside one std of GAT (0.4-0.6). The paper's gain over GCN-64 (+1.6 on Cora) is here a gain of the architecture and regularisation recipe (64 hidden, dropout 0.6, patience 100 with checkpoint), not of the learned coefficients. Differences between the three are smaller than the seed spread, with n = 6-10 I do not claim an order.
- Heads: 1 head x 8 is 0.4 below 8 heads (82.5 vs 82.9, within noise), and 1 head x 64 matches 8 x 8. Heads help here mostly as width, and make the training curve smoother (1x8 runs mostly hit the 1000 epoch cap, patience never fires).
- Attention weights (histogram figures): the learned coefficients are almost exactly uniform. Mean normalised entropy (attention entropy / log degree, 1 = uniform) of the main GAT is 0.999 in layer 1 and 0.997 in layer 2 on Cora, 1.000 and 0.999 on Citeseer. The share of attention on same-label neighbours is 0.8254 versus 0.8252 for uniform attention on Cora (layer 2: 0.8256), Citeseer 0.7166 vs 0.7166. So on these graphs the attention mechanism learns almost nothing beyond averaging, which is consistent with uniform attention matching it. Cause not tested here (small 140-label set, L2 + dropout 0.6 on `a` pushes the logits to ~0; more labels or a weaker L2 on `a` is the obvious follow-up).
- Early stopping: GAT checkpoints land late-ish and noisy (checkpoint epochs 74-573 in the logs); test accuracy at the stop epoch without restore is ~0.7 point lower (82.2), so the restore matters.

Not done: the 10-seed Kaggle run (notebook is queued, see below), no Pubmed or PPI, no t-SNE figure, the paper's 100-run averages (I use 6-10).

wandb (project papers-from-scratch, group 43_gat, offline, run files under `43_gat/wandb/`, gitignored): 21 distinct per-epoch keys: epoch, train_loss, train_ce, l2_term, train_acc, val_loss, val_acc, test_acc, grad_norm_W1, grad_norm_a1, grad_norm_W2, w_norm_W1, update_ratio_W1, hidden_act_mean, hidden_frac_neg, logit_std, attn1_norm_entropy, attn1_max_mean, attn2_norm_entropy, bad_count, epoch_time_s; plus W1_hist, W2_hist, attn1_hist and a summary run with the ablation table.

## Entry 4 - Kaggle notebook (2026-12-24)

Self-contained CPU notebook, 10 fresh seeds (100-109) on all 8 configs, built with `tools/make_notebook.py`, queued at `tools/kaggle/queue/43_gat/` (not launched, 200 min deadline). Every cell was executed locally against a temp dir (gradcheck, real-data smoke on Cora + Citeseer, shrunk full run, zips) before handing over. It will also complete the seeds the local run did not reach.

## Entry 5 - Kaggle hang fixed (2026-12-25)

Deviation first: the Kaggle notebook ran twice and did not finish. Both runs printed 16 results (seeds 100 and 101, all 8 configs) and then produced no output for 3.4 hours until the stage timeout (12600 s) raised TimeoutExpired. The stall started at the same run index (17th, main_gat seed 102) in both runs although the clock times differed (1008 s vs 1262 s), so it is not a time budget problem. Training that run alone, wandb off, takes 60 s here, so the training code is fine. The remaining suspect is wandb offline (init/finish repeated in one process); I could not reproduce it on the Mac, so this is the most likely cause, not a proven one. The doubled log lines are in the Kaggle capture of the notebook output (gradcheck prints once locally), not repeated work.

Fix: `run_experiments.py` now trains every (config, seed) in a child process with a 420 s timeout, retries once with wandb off if it fails or hangs, skips runs whose json exists, and does figures plus the wandb summary in a last child. Checked: gradcheck PASS (correct 7.0e-09 vs bugs 6.2e-04 to 9.6e-01), smoke on real data exits 0 in 12 s, and the full notebook run end to end locally on a 2-seed 6-epoch grid, rc 0 on every stage, 16 result jsons. Not checked: the real Kaggle environment.

## Entry 6 - Kaggle result, partial (2026-12-25)

**Deviations first.** The Kaggle kernel (version 3, child process per run) ended with status ERROR and only 42 of the planned 80 runs exist: seeds 100-104 for all 8 configs (40 runs) plus seed 105 for main_gat and uniform. Seeds 106-109 never ran. The results below are valid finished runs; no config was filled in. n per config is in the table. Raw: `logs/kaggle_<cfg>_s<seed>.json`, `logs/kaggle_*_attn.npz` (seed-wise attention), `logs/kaggle_results.json`, `logs/kaggle_summary.md`, `logs/kaggle_run.log` (full notebook log), `logs/gradcheck_kaggle.log`, figures `figures/kaggle_*.png`. The pulled out.zip / figs.zip / wandb zip do not exist (the notebook died before the zip stage); files come from /kaggle/working/src. wandb offline files exist for the first 26 wandb runs only (smoke plus seeds 100-101), they are not committed.

**Cause of the ERROR (from the log, not a guess about training).** Gradcheck passed on Kaggle, smoke exited 0. The first 16 full runs (seeds 100-101) took 25-45 s each. From main_gat seed 102 on, every child that started with wandb hung until its 420 s timeout, in a fresh process each time, and the retry without wandb finished in about 30 s. So each run cost about 7.5 min instead of 40 s, the 198 min deadline arrived after 42 runs, and the final figures/wandb-summary child (wandb again) was cut by the stage timeout (deadline + 600 s): papermill TimeoutExpired, status ERROR, no zips. Why wandb hangs after about 26 inits in a Kaggle session is not established. Fix in `run_experiments.py`: 150 s child timeout, wandb switched off for the rest of the run after the first wandb failure, finish step then runs without wandb, stage timeout deadline + 1200 s. Checked locally with a forced-timeout run (second config skipped the wandb attempt) and a real-data smoke; not checked on Kaggle.

Test accuracy, best checkpoint restored, seeds 100-104/105 (Planetoid fixed split):

| config | dataset | n | test % mean | std | min | max | paper |
|---|---|---|---|---|---|---|---|
| GAT 8x8 | Cora | 6 | 82.90 | 0.24 | 82.6 | 83.3 | 83.0 +- 0.7 |
| uniform 1/deg 8x8 | Cora | 6 | 82.85 | 0.40 | 82.2 | 83.4 | - |
| GCN weights 8x8 | Cora | 5 | 82.84 | 0.63 | 82.1 | 83.6 | GCN-64: 81.4 +- 0.5 |
| GAT 1 head x 8 | Cora | 5 | 82.12 | 0.50 | 81.5 | 82.7 | - |
| GAT 1 head x 64 | Cora | 5 | 82.58 | 0.61 | 81.8 | 83.5 | - |
| GAT 8x8 | Citeseer | 5 | 71.32 | 0.25 | 71.0 | 71.6 | 72.5 +- 0.7 |
| uniform 1/deg 8x8 | Citeseer | 5 | 71.34 | 1.00 | 70.1 | 72.7 | - |
| GCN weights 8x8 | Citeseer | 5 | 72.38 | 1.01 | 71.4 | 74.3 | GCN-64: 70.9 +- 0.5 |

Reading: same picture as the local run on fresh seeds. GAT matches the paper on Cora (82.9 vs 83.0), is 1.2 below on Citeseer (71.3 vs 72.5, n = 5), and uniform or GCN-weight averaging with the same recipe is within one std of GAT on both. Learned attention stays near uniform (normalised entropy of the main GAT in layer 1: 0.999 Cora, 1.000 Citeseer). Heads: 1 head x 8 is 0.8 below 8 heads on Cora, 1 x 64 is 0.3 below; with n = 5-6 and stds of 0.2-0.6 I do not claim an order.

**Not shown.** No 10-seed result (n = 5-6, not 10), no Pubmed or PPI, no explanation of why the attention is near uniform, no wandb record for runs after the 26th. Differences between GAT, uniform and GCN-weights are smaller than the seed spread, so this run does not show an attention gain.

## Entry 7 - Kaggle rerun, all 10 seeds (2026-12-25)

Kaggle CPU `pfs43-gat-cpu` version 4 (patched child timeout 150 s, wandb switched off after the first hang). Status COMPLETE. Seeds 100 to 109 for all 8 configs (80 runs, 10 per config); per-run json, the notebook run log and `gradcheck.log` are in `logs_kaggle_v4/`, figures in `figures_kaggle_v4/`. This supersedes the partial table of Entry 6.

Deviations first: one child (main_gat seed 102) still hit the timeout twice, visible as `TimeoutExpired` in `kaggle_run.log`; its json exists, so the run itself finished. wandb sync did not run on Kaggle (no API key), so there is no online wandb record for this run. 8 x 8 heads recipe as in Entry 1, early stop on val, test accuracy at the best-val checkpoint.

Test accuracy, mean and std over 10 seeds:

| config | test acc |
|---|---|
| Cora, GAT (8 heads x 8) | 82.66 +- 0.61 (paper 83.0) |
| Cora, uniform coefficients | 82.84 +- 0.51 |
| Cora, GCN-weight coefficients | 82.78 +- 0.71 |
| Cora, 1 head | 82.22 +- 0.57 |
| Cora, 1 head float64 | 82.59 +- 0.86 |
| Citeseer, GAT | 71.65 +- 0.56 (paper 72.5) |
| Citeseer, uniform | 71.35 +- 0.84 |
| Citeseer, GCN-weight | 72.12 +- 0.99 |

What this shows: GAT lands within 0.4 points of the paper on Cora and 0.9 below it on Citeseer. What it does not show an advantage for attention: the uniform and GCN-weight variants with the same recipe are within one std of GAT or slightly higher, and the learned Cora attention is near uniform (normalised entropy 0.999 in layer 1). So this reproduces the accuracy but not a benefit from learned attention at this setup. Seeds differ from the local run; one dataset split each.

## Entry 8 - Citeseer with the authors' feature dropout (issue #117)

Bar fixed before the run: 10-seed mean >= 71.8. **Met: 72.98** (paper 72.5 +- 0.7).

- `p_feat=0.6`: dropout on W h used in the aggregation, attention logits from the undropped W h, as in the authors' code. Gradcheck passes with it (worst 4.3e-7).
- Seeds 100-109, both arms on the Mac (4 single-thread processes, wandb offline): baseline 71.65 +- 0.56 (same mean as Kaggle), feature dropout 72.98 +- 0.62 (population std). Paired +1.33, t = 4.24, 9/10 seeds up.
- 3 of 10 feature-dropout runs hit the 1000 epoch cap. Attention still uniform (entropy 1.0000).
- Still different from the authors: input dropout mask shared across heads. Cora and the uniform / GCN ablations not rerun with feature dropout.
- Run: `sh run_featdrop.sh`, then `python summarize_featdrop.py`.
