# 48 - wav2vec 2.0

Baevski, Zhou, Mohamed, Auli. NeurIPS 2020. arXiv:[2006.11477](https://arxiv.org/abs/2006.11477). Category J (speech / representation learning). Issue #43.

Status 2026-12-24: code and gradcheck done, notebook queued for Kaggle, NO training result exists yet. The user moved all compute off the Mac while this was being built, so every number below that is not the gradcheck is missing on purpose. Result entries get added after the Kaggle run is pulled.

---

## Entry 1 - Setup and deviations (2026-12-24)

**Deviations from the paper, on purpose, listed first.**
- Scale. Paper: 7 conv layers (512 ch, total stride 320 at 16 kHz), 12 or 24 transformer layers, d 768 or 1024, 960 h of LibriSpeech, 64 GPUs. Here: 4 conv layers (32 ch, kernels 10/8/4/4, strides 5/4/4/2), 2 transformer layers, d 64, 4 heads, FFN 192, about 3328 unlabeled one-second clips. 20 ms frame hop and 48 frames per clip are the same frame rate as the paper.
- Data. LibriSpeech is too big for the budget. Real data used: Speech Commands v0.02 test-set tar (112 MB, 4890 one-second clips, 12 classes: 10 words, `_silence_`, `_unknown_`), downloaded by URL, averaged to 8 kHz. Splits are speaker-disjoint by hash of the speaker id: 3328 train (used UNLABELLED for pretraining), 275 val, 1287 test. The val split has no `_unknown_` clips (hash luck), so it is only used to pick the ridge lambda and to track a probe during pretraining.
- Downstream task is 12-way word classification with mean-pooled context vectors, not CTC speech recognition. A linear probe and a full fine-tune with n labelled clips per class (n = 2, 5, 10, 25). This is the paper's "few labels" idea (Section 4, 10 min / 1 h / 10 h), not its WER numbers.
- No group norm in the first conv layer and no conv positional embedding: LayerNorm after the conv stack, sinusoidal positions (reused from 18_transformer). Post-LN transformer blocks reused from 18_transformer (copied as `transformer18.py`), ReLU FFN instead of GELU.
- Quantiser: G=2 groups, V=40 entries (paper 2 x 320), entry dim 32, Gumbel softmax with straight-through, tau annealed from 2 to 0.5 by x0.999 per step (paper x0.999995). A linear layer projects the concatenated entries, as in the paper's `q`.
- Masking: start probability 0.1, span 4 (paper 0.065, span 10 on far longer sequences). About 30 to 35 percent of frames masked per clip. Distractors K=10 sampled uniformly from other masked frames of the same clip, kappa 0.1, alpha 0.1, as in the paper. Distractors identical to the positive (same code in every group) are masked out of the softmax (paper text is silent, fairseq does it).
- Left out: the feature-encoder L2 penalty, the paper's tri-stage lr and freezing the encoder during fine-tuning, SpecAugment-style masking in fine-tuning, language-model decoding. Optimiser Adam (0.9, 0.98), peak lr 1e-3, linear warmup then linear decay, grad clip 5, dropout 0.1.
- Ridge classifier (closed form, one-hot targets) as the "linear probe" instead of logistic regression. Lambda is picked from {1, 10, 100, 1000} on val, same grid for every arm.

**What the code is.** numpy only, hand-written backward for everything: strided conv by im2col (backward by col2im over kernel taps), GELU, LayerNorm, the transformer blocks, the product quantiser with straight-through Gumbel softmax, cosine contrastive loss with sampled distractors, diversity loss `L_d = 1/(GV) sum_g sum_v pbar log pbar`, Adam. Files: `w2v.py` (model, losses, backward, Adam, ridge), `data.py`, `pretrain.py`, `downstream.py`, `plot.py`, `run_kaggle.py`, `test_gradcheck.py`, `transformer18.py` (verbatim copy of 18_transformer/transformer.py, only the attention, FFN and LayerNorm primitives are used).

**Planned experiment (all on Kaggle).**
1. Pretrain `main` (alpha 0.1) and `nodiv` (alpha 0, diversity-loss ablation), 2500 steps, batch 16, in parallel.
2. Few-label comparison on the speaker-disjoint test split, 3 label-sampling seeds, n per class in {2, 5, 10, 25}: frozen random-init encoder + probe, frozen pretrained encoder + probe, random-init trained on the labels, pretrained fine-tuned on the labels (150 steps). Plus the nodiv checkpoint with the probe only.
3. Logged to wandb (group `48_wav2vec2`): per 25 steps loss, contrastive loss, diversity loss, contrastive accuracy, code perplexity, batch-averaged assignment entropy, cos margin, feature std, mask fraction, duplicate-distractor fraction, tau, lr, total / conv / context / quantiser grad norms, weight norm, step time, clips per second, plus val loss / val accuracy / val perplexity / val probe accuracy every 250 steps and a code-usage histogram. 26 scalar keys per row (counted from a logged row) plus the histogram.

## Entry 2 - Gradcheck (2026-12-24)

`test_gradcheck.py`, float64, central differences, per-tensor median relative error with an absolute floor 1e-8, 20 random entries per tensor. Tiny model (C 4, d 8, 2 heads, 2 layers, G 2, V 3, 5 frames). Gumbel noise, masks and distractors are fixed by the seed so the loss is a deterministic function of the parameters. Raw log: `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`.

The training forward is piecewise constant in the logits (one-hot), so finite differences cannot see the straight-through gradient directly. Two views handle that: `soft` (forward uses the softmax, the gradient is exact) and `ste`, where `y = hard_ref + softmax(l) - softmax_ref` has the same value as the hard forward at the base point and its true derivative there equals the straight-through gradient the training uses. The check on the `ste` view is therefore a check of the actual training backward.

| view | tensors | worst per-tensor median |
|---|---|---|
| pretraining, soft | 44 | 3.0e-07 |
| pretraining, ste (training gradient) | 44 | 4.5e-07 |
| classification (conv, LN, proj, 2 transformer layers, head) | 38 | 2.3e-08 |

Passed on the first full run. Not a flat floor: eps sweep, worst median of the pretraining ste view, 2.9e-2 (eps 1e-2), 9.2e-4, 4.6e-7, **3.1e-8 (eps 1e-5)**, 4.5e-7, 3.1e-6, 3.5e-5 (eps 1e-8). Truncation error falls with eps, roundoff rises as eps shrinks, minimum near 1e-5. The classification view has the same shape (min 1.7e-9 at 1e-5). A real bug would stay flat across eps.

Negative controls, each injected into the backward, all caught (threshold 1e-3): Gumbel backward without 1/tau 0.60, cosine backward without the norm term 0.22, diversity gradient sign flipped 1.0, attention backward without 1/sqrt(d_k) 0.61.

What this does not show: that the model learns anything (the gradient is right, the objective may still be too hard at this scale); the sampled distractors and the dup-mask are treated as constants, which is the correct derivative but is not tested against a different sampling scheme.

## Entry 3 - Pilots that were killed (2026-12-24)

Two short local pilots were started to size the run, then killed when compute moved off the Mac. They are NOT results: unfinished, single seed, no checkpoint, no downstream test, and the learning-rate schedule was cut off. Recorded only because they show the objective can move at all.
- Pilot A (900-step schedule, killed at step 575): contrastive loss sat at chance (ln 11 = 2.40) for the first ~300 steps, then fell to 1.92; contrastive accuracy went from 0.09-0.13 (chance 0.09) to 0.27-0.32; code perplexity fell from 75 to about 20 of 80, so part of the codebook is unused (diversity weight alpha 0.1 is weak). A 6-per-class val ridge probe read 0.25 at step 150 (this log was overwritten, numbers above are from the terminal).
- Pilot B (480-step schedule with faster tau decay, killed at step 275): lm 2.30, acc 0.18, ppl 50 (`logs/aborted/pre_local.*`).
- Speed on the shared Mac: about 0.35 s per step at batch 16 (45 to 160 clips/s depending on load).

## Entry 4 - Results (to be added after the Kaggle run)

Pull `out.zip`, `figs.zip` from `srijan1upadhyay/pfs48-wav2vec2-cpu` and fill in: pretraining curves (`figures/pretrain_main.png`), few-label table and figure (`logs/down_main_sall_table.md`, `figures/downstream_main_sall.png`), diversity ablation (`figures/pretrain_nodiv.png`, `logs/down_nodiv_sall_table.md`). Things the run can and cannot show: it compares pretrained vs random init with at most 3 label-sampling seeds and ONE pretraining seed per arm, on 3328 unlabeled clips; any gap smaller than the seed spread should be read as noise. It does not reproduce WER numbers, does not test scaling, and the diversity ablation is one seed.

## Entry 5 - Kaggle run, results (2026-12-24)

Entry 4 above is the superseded placeholder. Deviations first: ONE pretraining seed per arm (main and no-diversity), 3 label-sampling seeds for the downstream numbers (the plus-minus is over label sampling only, not over pretraining), 2500 steps each, a 115,536-parameter model on 3,328 unlabeled Speech Commands clips (12 classes, chance 0.083), 2 transformer layers, d 64. Both pretraining runs and all downstream runs finished with no deadline cut (pretraining summary: 2500 of 2500 steps). Logs `logs_kaggle/`, figures `figures_kaggle/`. Gradcheck passed in the notebook.

Accuracy on the speaker-disjoint test split, mean +- std over 3 label seeds (chance 0.083):

| labels per class | frozen random encoder + probe | frozen pretrained encoder + probe | random init, trained on labels | pretrained, fine-tuned |
|---|---|---|---|---|
| 2 | 0.139 +- 0.018 | 0.195 +- 0.010 | 0.150 +- 0.012 | 0.171 +- 0.010 |
| 5 | 0.147 +- 0.006 | 0.246 +- 0.016 | 0.168 +- 0.012 | 0.199 +- 0.025 |
| 10 | 0.154 +- 0.008 | 0.265 +- 0.024 | 0.197 +- 0.005 | 0.256 +- 0.030 |
| 25 | 0.171 +- 0.015 | 0.300 +- 0.025 | 0.219 +- 0.019 | 0.270 +- 0.021 |

Diversity-loss ablation (alpha = 0, probe on frozen encoder): 0.172, 0.253, 0.277, 0.342 at 2, 5, 10, 25 labels per class, against 0.195, 0.246, 0.265, 0.300 for the main model.

What it shows: self-supervised pretraining helps. A frozen pretrained encoder with a linear probe beats a frozen random one by 0.06 to 0.13 absolute at every label count, and pretrained fine-tuning beats training from random init at every count (0.171 vs 0.150 at 2 labels, 0.270 vs 0.219 at 25), though the fine-tuned gap at 2 and 10 labels is within about one standard deviation. This is the paper's few-label direction, at toy scale.

What it does not show: the diversity loss does not help here. Without it (alpha 0) the pretraining contrastive accuracy is higher (0.643 vs 0.537 at the end) and the 25-label probe is better (0.342 vs 0.300); at the other counts the two are within noise. One pretraining seed per arm means that gap could be seed luck, but there is no evidence for the paper's claim that the codebook diversity term is needed. Also not shown: any word-error-rate result (this is a classification stand-in, not LibriSpeech ASR), and anything at the paper's scale. Fine-tuning is below frozen probing at several counts, so with this little data fine-tuning mostly overfits.

## Entry 6 - 3 pretraining seeds (issue #118)

Bars fixed before the run, 25 labels per class: (1) main probe - random probe >= 0.05 in every pretraining seed; (2) main - nodiv probe >= +0.02 mean.

- `python run_seeds.py`: 6 pretrains x 2500 steps + downstream on the Mac, 4 single-thread processes, 13.7 min, wandb offline. Seed 0 rerun here too, nothing mixed with Kaggle.
- Bar 1 **met**: 0.144 / 0.140 / 0.136. Main 0.311 +- 0.004, random 0.171.
- Bar 2 **missed**: -0.001 / -0.006 / -0.002. nodiv 0.314 +- 0.004. The +0.04 for nodiv in entry 5 was seed/label noise or platform, it does not repeat.
- Fine-tuned main 0.246 +- 0.005 at 25 (scratch 0.219), below the frozen probe at every n.
- Tables: `logs/seeds_summary.md`. Per-run `logs/pre_*_p*.jsonl`, `logs/down_*_p*.json`. Figure `figures/seeds_downstream.png`. Checkpoints not committed.
