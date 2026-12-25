# 20 — Language Models are Unsupervised Multitask Learners (GPT-2)

Radford, Wu, Child, Luan, Amodei, Sutskever. OpenAI 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
Issue: #15 (decisions are commented there as they were taken). Category E (Transformer / LLM).

numpy only, manual backward, no autograd. Real data: WikiText-2 raw. The paper's zero-shot tables (LAMBADA, CBT, translation, QA) need a 40 GB WebText model and are NOT reproduced; this folder reproduces the architecture, the byte-level BPE input representation and the two stated modifications (pre-LN placement, depth-scaled init), and ablates the last two.

---

## Entry 1 — What the paper says that is testable here (Sections 2.2, 2.3)

Read with `pdftotext`. The relevant text is two short paragraphs:
- 2.2: byte-level BPE, base vocabulary 256, but BPE is "prevented from merging across character categories for any byte sequence", with an exception for spaces. Reason given: without it BPE spends slots on `dog.`, `dog!`, `dog?`.
- 2.3: GPT-1 architecture with "Layer normalization was moved to the input of each sub-block ... and an additional layer normalization was added after the final self-attention block. A modified initialization ... We scale the weights of residual layers at initialization by a factor of 1/sqrt(N) where N is the number of residual layers." Context 512 -> 1024, batch 512, vocab 50,257.
- N = number of residual layers. Each block adds two residual contributions (attention, MLP), so N = 2 * n_layer. That is the 1/sqrt(2*n_layer) in the task and in `gpt2.init(scale_resid=True)`, applied to the output projections of attention (`Wo`) and MLP (`W2`), the two matrices that write into the residual stream.
- Not in the text (so my choices, not the paper's): GELU (taken from GPT-1), std 0.02 (from the GPT-2 code, not the paper), AdamW, cosine schedule, dropout 0.1, weight tying (the paper says nothing; the released model ties output and input embedding, and the task asked for it).

Scale deviations, stated up front: 0.94M parameters (d=128, 4 heads, 4 layers, ff 512) vs 117M; context 128 vs 1024; V=1024 (256 bytes + 768 merges) vs 50,257; training data 4.2M tokens (10.9 MB) of WikiText-2 vs 40 GB WebText.

## Entry 2 — Implementation

- `gpt2.py`: forward + hand-written backward. Causal mask via `np.tri`, attention backward through softmax, LN backward, tanh-GELU, tied output `logits = LN_f(x) @ tok.T` (no bias). Two variants behind `cfg["ln"]`: `pre` (paper) and `post` (original Transformer / BERT placement, no final LN). Residual-stream RMS is recorded per block for the ablation.
- `data.py`: own byte-level BPE. `25_bpe_tokenizer/bpe.py` is word-level with a `</w>` end-of-word marker and works on characters, so it can not be reused as is; I kept its incremental idea (pair counts plus a pair -> words index) but over byte ids with no end marker. Pretokenizer is GPT-2's regex (contractions, ` ?letters`, ` ?digits`, ` ?other`, whitespace), so merges stay inside a character category and a space belongs to the next word (the paper's exception). Learned on the train split only: 4,240,471 train tokens / 444,096 val tokens, 2.57 bytes per token. First merges `' t' 'he' ' a' 'in' ' the'`, last `' began' ' 196' ' dif'`. Encode/decode round trip is exact on the whole val split (asserted in `prepare`) and on multi-byte unicode (tested).
- `train.py`: AdamW (wd 0.1 on matrices, not on biases / LN / positions), grad clip 1, linear warmup then cosine to 10%, LR schedule tied to min(steps, time budget) so a deadline still ends annealed. A non-finite step stops the run and is recorded as `diverged_at` (needed because post-LN is the likely casualty), last finite parameters are evaluated.
- Perplexity vs context length: for each c in 1..128, the first 131,072 val tokens are cut into non-overlapping windows of c tokens and scored; a token sees at most c-1 predecessors, so this is the usual "how much does context help" curve. Also the per-position loss for full 128 windows. Token perplexity is per BPE token (V=1024); bits per byte is `nll / bytes_per_token / ln 2` and is the number to compare across anything with a different tokenizer. The paper's WikiText-2 PPL (29.41 for 117M) is word level, zero-shot after detokenization: not comparable and not compared.
- Baselines on the same tokens and the same val split: uniform (1024), unigram (add-1), bigram `p(w|prev) = (c(prev,w) + a*uni(w)) / (c(prev) + a)` with `a` picked on the last 10% of train (grid 0.1..1000, picked 100, interior of the grid): unigram ppl 402.9 / 3.359 bpb, bigram ppl 65.0 / 2.337 bpb.

## Entry 3 — Gradient and leakage checks (`logs/gradcheck.log`, PASS)

float64, 2 layers, d=8, 2 heads, causal, tied output, dims small enough to run in ~1 min.
- Finite differences on all 36 tensors, pre-LN and post-LN, eps 1e-6: worst per-tensor median relative error 9.5e-8 (pre), 1.4e-7 (post).
- Noise vs bug, eps sweep 1e-3 / 1e-5 / 1e-7: worst median 3.6e-7 / 1.1e-8 / 1.3e-6. Falls then rises (truncation then roundoff), the U shape of numerical noise, not a flat floor.
- Negative controls, each must FAIL and did: attention backward without 1/sqrt(d_k) 3.7e-1, wrong GELU derivative 2.0e-1, tied-embedding output-side gradient dropped 7.6e-1, residual-path gradient dropped (pre and post) 1.0. A gradcheck that passes all of these is not testing anything.
- `bk` (key bias) has an exactly zero gradient because softmax is shift invariant; checked as "gradient is zero and finite difference is zero" instead of a relative error. `lnf.*` has zero gradient in post-LN (unused), same check.
- Causal mask, numerically: change the token at position t, logits at positions < t differ by exactly 0.0 (positions >= t by >= 0.98, sanity). The gradient of the loss at position i with respect to the embedding of every token at j > i is exactly 0.0 (for j <= i it is 0.4, sanity). Negative control (mask removed in the forward): past logits change by 0.89 and the future-token gradient is 0.18, both detected. Caveat on the gradient half: it uses distinct token ids per position and subtracts the tied output-side term, which is the only way a row of the shared table gets a gradient from the input side.

## Entry 4 — Smoke on real data, and a local pilot (not the result)

Smoke (`pipeline.py smoke`, real WikiText-2, 40 steps, all three runs, every code path including final sweep, samples, wandb offline, plot): runs finish in 2 min, val ppl 380-405 (barely under unigram 403, as expected after 40 steps). Logs `logs/smoke/`, figures `figures/smoke/`. This is a pass of the pipeline, not a result.

Pilot (one run, `main`, 400 steps of 16 x 128 tokens = 0.8M tokens = 0.19 epoch, 3 min on the Mac, ~4,400 tokens/s): val ppl 107 on 32 windows, 110.0 on the full val split (2.632 bpb), still above the bigram (65.0 / 2.337 bpb) and falling. Ppl vs context: 122.5 (c=1), 118.2 (2), 114.4 (4), 111.5 (8), 110.1 (16), 109.3 (32), 109.5 (64), 109.9 (128) on a 16k-token prefix: context helps up to ~32 tokens, then flat at this stage. `logs/pilot/`, `figures/pilot/`. Samples are still byte-soup ("The Pracessa Peth , which teman ...") with correct WikiText punctuation spacing: expected for 0.2 epoch. The pilot is a sanity check that the model learns, the claims below wait for the notebook.

## Entry 5 — Notebook (queued, not run)

`tools/kaggle/queue/20_gpt2/pfs20-gpt2-cpu.ipynb` (self-contained, CPU): gradcheck, smoke on real data, then `pipeline.py full` = `main` (pre-LN, scaled init), `postLN`, `noScaleInit` in parallel, 5000 steps of 16 x 128 tokens (10.2M tokens, 2.4 epochs), val every 250 steps, 180 min deadline. wandb project papers-from-scratch, group 20_gpt2, 23 train keys per 10 steps plus val_loss / val_ppl / val_bpb.

Hypotheses written before the run (so they can be wrong): (1) `main` beats the bigram (< 65 ppl) and the context curve keeps falling past 32 tokens; (2) post-LN at lr 1e-3 is worse than pre-LN or needs the 200-step warmup to survive, with block-0 gradient norm much smaller than the last block's (the plot `grad_norm_block0` shows it); (3) the 1/sqrt(2N) init matters little at 4 layers (N=8, scale 0.35), since the paper motivates it by depth. If (3) turns out a null result it gets reported as one.

## Results - Kaggle run (2026-12-24)

Kaggle CPU `pfs20-gpt2-cpu`, 185.8 min total. Three runs in parallel (pre-LN scaled init `main`, `postLN`, `noScaleInit`), 0.94M params, byte-level BPE V=1024 on 4.24M train tokens. Logs `logs_kaggle/`, curve `figures_kaggle/kaggle_curves.png`, final numbers `logs_kaggle/summary.json`.

**Deviation first: no run finished its schedule.** All three were planned for 5000 steps and were killed by the run deadline (rc -9, 178 min) at about step 3490-3500 (about 725 tokens/s each). The per-run result json and the notebook's own figures were never written, so the curves here are parsed from the training logs, and the last eval is at step ~3490, not 5000. wandb sync also failed (no key); nothing is on wandb.

| run | last eval step | val ppl | val bpb |
|---|---|---|---|
| main (pre-LN, scaled init) | 3486 | 41.43 | 2.085 |
| post-LN | 3500 | 39.58 | 2.060 |
| no scaled init | 3492 | 41.43 | 2.085 |

Baselines on the same val split: unigram ppl 402.9, bigram (add-alpha 100) ppl 65.0, uniform 1024. All three models beat the bigram by a wide margin, so hypothesis (1) holds for the bigram part (I did not check the context-length curve).

What it says:
- **Hypothesis (2) was wrong.** I expected post-LN at lr 1e-3 to be worse or unstable. It was slightly BETTER (39.6 vs 41.4 ppl) and did not diverge. At this size (0.94M params, 4 layers) and 3.5k steps the pre-LN advantage the paper family relies on does not show. Single seed, one learning rate, so this is not evidence against pre-LN at scale.
- **Scaled residual init made no measurable difference** (41.427 vs 41.426 at the last eval; the two logs differ early on, e.g. step 500 ppl 91.2 vs 92.8 and a different residual-norm trace, so the flag is active, they just converge). Also single seed.
- Because the runs stopped before the schedule ended, the learning rate was still at 1e-4 and not annealed to its floor; the numbers would likely drop a little with the full 5000 steps.

## Results - Kaggle long rerun (2026-12-25)

Kaggle CPU `pfs20-gpt2-cpu-long`: same code and args as the first Kaggle run, deadline 360 min instead of 178 (pipeline `full 351 5000`). Files: `logs_kaggle_long/` (three train logs, gradcheck log, data stats), `figures_kaggle_long/kaggle_long_curves.png` (parsed from the EVAL lines of the train logs, plotted by me afterwards).

**Deviations first.**
- All three runs trained the full 5000 steps (last EVAL at step 5000, 261 min, no deadline hit: the 351 min deadline was not reached, the train step ended at 276.6 min, the notebook at 285.1 min). But all three exited rc 1: the `final` stage (900 s timeout) timed out, in the traceback inside the full-val pass `nll_windows(P, va, T)` (train.py line 83). That is the last line of the stage, so the context-length sweep before it finished, but nothing after the stage ran: no result json, no context-length curve, no samples, no params npz, no notebook figures. I did not check why the full-val pass is slow on Kaggle; the three runs share about 4 cores.
- wandb: offline dirs exist but were not committed (binary files) and `wandb sync` failed again (rc 1, no key).
- Val numbers below are the periodic EVAL numbers, which use 128 windows of 128 tokens (16,384 tokens) of the val split, same protocol as the first Kaggle run. They are not the full-val numbers (never produced).
- Single seed per run.

| run | step | val ppl | val bpb | first Kaggle run (about step 3490) |
|---|---|---|---|---|
| main (pre-LN, scaled init) | 5000 | 35.71 | 2.0021 | 41.43 / 2.085 |
| post-LN | 5000 | 33.93 | 1.9733 | 39.58 / 2.060 |
| no scaled init | 5000 | 35.05 | 1.9915 | 41.43 / 2.085 |

Same runs at step 3500 (so the schedule difference is visible): main 38.89, post-LN 36.76, no scaled init 38.49 (long run) against 41.43, 39.58, 41.43 for the first run's last evals. Baselines unchanged (bigram 65.0, unigram 402.9). The final eval of each run is a 250-step eval in the log, 20 evals per run.

**Was the earlier "cut by deadline" claim right?** Partly. Right: the first run did stop at about step 3500 of 5000 and the long run shows the 5000-step number is much lower (main 41.43 to 35.71, post-LN 39.58 to 33.93). The detail written in the first entry was wrong: "the learning rate was still at 1e-4 and not annealed to its floor". In `train.py` the LR progress is `max(step/steps, elapsed/budget)`, so the schedule is compressed to the time budget and the first run did anneal, its logged lr at step 3450 is exactly 1.00e-04 (the 10% floor). The runs were stopped by the budget with an annealed (shortened) schedule, they were not killed mid-schedule. In the long run lr at step 3500 is 2.85e-04 and ends at 1.00e-04 at step 5000. Also the first journal text said "rc -9": I only checked the first-run logs, not its notebook log, so I take that as written.

**What the long run says about the three hypotheses.**
- (1) Beats bigram: yes, all three at 34-36 ppl vs 65.0. Context-length curve still not measured (the final stage failed).
- (2) Post-LN worse or unstable: wrong again. Post-LN stays ahead at every logged eval from step 1000 on (63.2 vs 69.3 at 1000, 45.1 vs 49.5 at 2000, 33.93 vs 35.71 at 5000), no divergence. Block-0 gradient and residual traces are in the logs, I did not analyse them. Single seed, one lr, a 0.94M-parameter model, so this says nothing about pre-LN at scale.
- (3) Scaled init matters little: at 5000 steps the no-scaled-init run is slightly better than the scaled one (35.05 vs 35.71 ppl, 0.011 bpb). I read that as no benefit at this depth, not as evidence the scaling hurts, since a single seed can move that much. The first run's 41.427 vs 41.426 was a coincidence of two different eval steps (3486 vs 3492); the long run shows they are not identical.

**Not established:** seed variance (none measured), full-val numbers, the context-length curve, samples, anything about 117M-scale behaviour.
