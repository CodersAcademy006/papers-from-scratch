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


## Entry 2 — Implementation, gradcheck, ablations (2026-12-24)

Transcribed Sections 3.1-3.5 and 5.3-5.4 while writing the code. numpy only, manual backward, no attention library. Files: `transformer.py` (model + backward), `train.py`, `test_gradcheck.py`, `plot.py`.

**Model.** Post-LN encoder-decoder, d_model 128, 4 heads (d_k 32), FFN 512, 2 encoder + 2 decoder layers, dropout 0.1 on sublayer outputs and embedding+PE sums, sinusoidal PE, embeddings times sqrt(d_model), causal mask in decoder self-attention, padding masks on source keys. 1.95M parameters. Label smoothing 0.1. Adam (0.9, 0.98, 1e-9) with the paper's schedule d^-0.5 * min(step^-0.5, step * warmup^-1.5). Greedy decode.

**Deviations from the paper, on purpose.**
- Warmup 400 steps and a 0.5 factor on the learning rate (peak 2.2e-3) instead of 4000 warmup, because only about 900 steps fit in the 22 minute budget.
- Source and target have separate 4000-word vocabularies (the shared Europarl corpus from 15), so three-way weight tying is not possible. I tie only the decoder embedding and the output projection.
- Greedy decoding, no beam, no checkpoint averaging. Attention projections have no bias (as printed), FFN does. LayerNorm eps 1e-6.
- The decoder starts from `<s>` (id 1); 15_gru started from a zero vector.

**Gradcheck** (`logs/gradcheck.log`). Float64, d=8, 2 heads, 2+2 layers, padded source and target, all 62 tensors, 30 random entries each, central differences, relative error with an absolute floor of 1e-8. Worst per-tensor median 7.0e-8, most medians 1e-9 to 1e-8. Noise vs bug: repeated at eps 1e-3, 1e-5, 1e-7, the worst median goes 1.5e-6, 7e-9, 4.8e-7. That is the truncation (eps^2) and roundoff (1/eps) bowl, not a flat error floor; a flat floor would mean a bug. Negative control: removing the 1/sqrt(d_k) from the attention backward gives worst median 0.61 and the test FAILS, so the check can fail. Also passes with PE off and 1 head. It passed on the first run, no fixes needed.

**Run.** Three runs in parallel on the loaded Mac (other jobs running), each with a 22 minute deadline. Only 5 epochs (about 910 steps) fit, about 350 s per epoch under contention. Every model was still improving at the deadline, so all numbers are under-trained and single-seed.

| run | best val BLEU (500) | TEST BLEU (2000 pairs, greedy) | val NLL |
|---|---|---|---|
| 4 heads + PE (base) | 14.79 | **13.74** | 2.58 |
| 1 head + PE | 15.36 | 14.09 | 2.59 |
| 4 heads, no PE | 13.72 | 12.66 | 2.67 |
| 15_gru, 25 epochs (paper 15) | 11.1 | 10.35 | n/a |

Test BLEU is the final model, which was also the best-val one in every run. The Transformer beats the GRU by about 3.4 BLEU on the same 2000 test pairs with 5 epochs instead of 25. Curves: `figures/training_curves.png`, `figures/ablation_bleu.png`.

**Ablations (paper Table 3 idea).** Removing PE costs about 1.1 BLEU on test and 0.09 val NLL, with the NLL gap present from epoch 3 on. Word order matters even for 3-10 word sentences, though the causal decoder mask leaks some order by itself. 1 head vs 4 heads: the 1-head run is 0.35 BLEU ahead on test and level on val NLL (2.59 vs 2.58), which is inside what I would expect from seed noise, so I do not claim 1 head is better. The paper found 1 head about 0.9 BLEU worse at base size. I do not reproduce a loss from fewer heads at this tiny scale and short training, and I did not run extra seeds.

**Heatmaps** (`figures/heatmap_*.png`, base model, teacher forced on test pairs 0 and 3, last layer). Decoder cross-attention is roughly diagonal: "unsettled" attends to "unruhen", the first target words attend to the first source word, end-of-sentence to the final period. Different heads put mass on different source words for the same target word. Encoder and decoder self-attention maps are in the same folder.

**Samples** (`logs/base.json`): "sie beträgt lediglich 1 % der gesamtsumme ." gives "it is only <unk> % of <unk> % ." (reference "it is only 1 % of the total ."). Numbers and rare words become `<unk>`, same vocab limit as 15_gru. Meaning drifts on longer ones.

**Logs.** wandb project papers-from-scratch, group 18_transformer, runs base / heads1 / nope, 24 distinct keys (loss, nll, ppl, lr, grad/update/weight norms, update-over-weight, logit std, attention entropies, FFN active fraction, tokens/s, step time, RSS, val BLEU/NLL/ppl, hyp length, more), run offline then `wandb sync`. Raw logs and per-epoch json in `logs/`.

**Not done.** No beam search, no extra seeds, no longer run; limited by the Mac budget.
