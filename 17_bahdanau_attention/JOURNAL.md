# 17 — Neural Machine Translation by Jointly Learning to Align and Translate

Bahdanau, Cho, Bengio. ICLR 2015. arXiv:[1409.0473](https://arxiv.org/abs/1409.0473).

Category D (RNN / sequence).

---

## Entry 1 — Read-ahead notes (2026-12-23)

Read Section 3 (3.1 decoder with attention, 3.2 BiRNN encoder), part of Section 5. Not yet read: Appendix A model
details (exact equations for the gated unit, alignment MLP sizes).

- Context vector per target step: c_i = sum_j alpha_ij h_j, alpha_ij = softmax_j(e_ij), e_ij = a(s_{i-1}, h_j)
  with a a small feed-forward net trained jointly (soft alignment, fully differentiable, no latent variable).
- Encoder is a bidirectional RNN; annotation h_j = [h_fwd_j ; h_bwd_j].
- Decoder state s_i depends on s_{i-1}, y_{i-1}, c_i; the alignment uses s_{i-1} (state BEFORE emitting y_i).
- Model name RNNsearch (vs RNNencdec baseline), trained at max length 30 and 50. Paper's headline: attention does not
  degrade with sentence length, fixed-vector baseline does. That is the curve to reproduce on small data.
- Alignment matrices (Fig 3) are a free qualitative figure, can plot from alpha.
- Same corpus as 15/16.


## Entry 2 — Implementation, gradcheck, runs, result (2026-12-24)

Read Appendix A before coding. Things that differ from the 15 GRU and are easy to get wrong:
- Here z gates the NEW candidate: s_i = (1-z) s_{i-1} + z s~. In paper 15 z gated the OLD state. Same family, opposite convention, so I wrote both literally.
- Reset gate is applied BEFORE the U matmul in the encoder and the decoder (15 had the decoder after).
- The output layer reads s_{i-1}, y_{i-1} and c_i (not the new state s_i). The alignment also uses s_{i-1}. So c_i is computed first, then the gates, then the new state, and the output uses the old one.
- s_0 = tanh(Ws h_back_1), the backward annotation of the first word, which has seen the whole sentence.

**Model.** BiGRU encoder 128 per direction (annotation 256-d, same width as the plain GRU's summary vector), additive attention (hidden 128), GRU decoder 256, maxout pool 2 (128 units) then low-rank Gl Gr (64) then softmax, E=128, no biases. 2,238,592 parameters, all numpy, manual backprop through the attention softmax, both encoder directions (with padding masks) and the decoder (`attn_nmt.py`). Same data (`15_gru/data`, 24,994 train), optimiser (Adadelta rho .95, clip 5, batch 64) and greedy BLEU code as paper 15.

**Gradcheck** (`test_gradcheck.py`, `logs/gradcheck.log`): float64, padded source and target, weights perturbed by N(0, 0.5). All 32 tensors pass, medians 2e-9 to 3e-7 at eps 1e-6. The error GROWS as eps shrinks (Wa median 4.9e-8 at 1e-5, 3.2e-7 at 1e-6, 3.3e-6 at 1e-7, `logs/gradcheck_eps_sweep.log`). A real backward bug does not do that, float64 round-off in the numerator does. All three eps pass the 1e-5 bar.

**Runs.** The Mac was shared with other jobs (load average 20 to 90), so epoch time swung from 37 s to 323 s.
1. First attempt killed after 6 epochs (323 s/epoch, would have given about 8 epochs); log kept in `logs/aborted_run1/`.
2. Main run, 24 min deadline, reached 17 of 25 epochs (`logs/train.json`, wandb `rnnsearch`).
3. Continuation 17 to 25 from the epoch-16-best params with a FRESH Adadelta state (`logs/cont/`, wandb `rnnsearch_cont`) so the epoch budget equals the baseline's 25. The Adadelta restart is a small deviation.
Checkpoint is best val BLEU on 500 val pairs (epoch 23, 12.36), never chosen on test. 21 distinct wandb keys per run.

**Result.** Test BLEU on all 2,000 test pairs (greedy): **RNNsearch 11.73 vs plain GRU 10.35** (`logs/test_bleu.json`; I re-ran the 15 model through its own code and got the same 10.346, so the pipeline is the same). The epoch-16 checkpoint scored 10.27 on test (`logs/test_bleu_ep16_ckpt.json`), so the margin appeared only in the last 8 epochs. It is +1.4 BLEU on one seed, so treat it as a lead, not a proof. Final train loss 1.80 vs 1.86 for the baseline.

**By source length** (`figures/bleu_by_length.png`): attention is ahead in every bucket (3-4 words 13.7 vs 11.3, 5-6 12.95 vs 12.74, 7-8 10.1 vs 8.8, 9-10 12.3 vs 10.3; n = 110/562/720/608). The paper's headline (baseline falls off with length) is NOT reproduced: the corpus is capped at 10 words, so there are no long sentences, and the baseline does not fall off here either.

**Alignments** (`figures/alignments.png`, 8 test sentences). Attention started uniform (entropy 1.95 nats = ln 7) and stayed so for about 8 epochs, then sharpened (entropy 1.24, mean peak weight 0.53 at epoch 25, `figures/training_curves.png`). Some rows follow the words: "positive" attends to "positive", "russland" gets all the mass for "russia". Many rows stay diffuse. The paper's clean Fig 3 diagonal is only partly there.

**Outputs** (`logs/test_examples.json`): still lots of `<unk>` and meaning drift ("who is to reason for <unk> to be <unk> ?" for "whom should we urge to respect human rights ?"). 25k pairs.

**Deviations from the paper.** Scale (E128/H256 vs 620/1000), 10-word corpus instead of WMT with length 30/50 training, greedy instead of beam, Adadelta with clip 5, Adadelta state reset once at epoch 17, one seed, no sentence-length curve beyond 10 words.
