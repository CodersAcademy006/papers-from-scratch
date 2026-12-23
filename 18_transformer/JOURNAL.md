# 18 — Attention Is All You Need

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. NIPS 2017. arXiv:[1706.03762](https://arxiv.org/abs/1706.03762).

Category E (Transformer / LLM).

---

## Entry 1 — Read-ahead notes (2026-12-23)

Read Section 5.3 (optimizer, LR schedule), 5.4 (regularisation) headlines and the architecture section outline.
Not yet read line by line: Sections 3.2-3.5 equations (will transcribe at implementation time).

- Post-LN residual blocks (LayerNorm(x + Sublayer(x))), NOT the pre-LN used by 11_vit. Dropout on each sublayer output
  before the add, and on embedding + positional sums.
- Scaled dot-product attention softmax(QK^T / sqrt(d_k))V, multi-head with h=8, d_k=d_v=64 in the base model.
- Sinusoidal positional encoding; embedding weights shared between input embedding, output embedding and pre-softmax
  linear, with embeddings multiplied by sqrt(d_model).
- Adam beta1=0.9, beta2=0.98, eps=1e-9; lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5), warmup 4000.
- Label smoothing 0.1 (hurts perplexity, helps BLEU per the paper), dropout 0.1 base.
- Reuse 08-11 conventions: 04_adam, 05_layernorm already exist in the repo, 11_vit has attention.py to adapt.
- Task (no WMT here): same tiny parallel corpus as 15/16/17 so Transformer vs Bahdanau vs seq2seq is a controlled comparison.
