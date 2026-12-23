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
