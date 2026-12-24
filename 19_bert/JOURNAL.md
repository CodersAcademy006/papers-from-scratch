# 19 - BERT

Devlin, Chang, Lee, Toutanova. NAACL 2019. arXiv:[1810.04805](https://arxiv.org/abs/1810.04805). Issue #14.

Category E (Transformer / LLM).

---

## Entry 1 - Read-ahead notes (2026-12-24)

Read Sections 3 (architecture, input representation, MLM, NSP) and the pre-training details in Appendix A. Fine-tuning (Section 4, GLUE/SQuAD) is out of scope for this folder: no downstream data, and the point here is the pre-training objective.

- BERT is the Transformer **encoder** only (bidirectional self-attention, no causal mask), post-LN like paper 18, but with GELU in the FFN and **learned** position embeddings.
- Input = token embedding + segment (A/B) embedding + position embedding. Sequence is `[CLS] A [SEP] B [SEP]`.
- MLM: pick 15% of positions; replace with `[MASK]` 80%, a random token 10%, keep the token 10%. Loss is cross entropy on those positions only, over the vocab. The output layer reuses the token embedding matrix (tied) plus a bias, after a dense+GELU+LayerNorm transform.
- NSP: 50% of the time B is the true next sentence (IsNext), 50% a random sentence (NotNext). Binary classifier on the final `[CLS]` vector (through a tanh pooler layer in the released code). Loss = mean MLM loss + mean NSP loss.
- Paper recipe: Adam lr 1e-4, beta (0.9, 0.999), weight decay 0.01, 10k warmup then linear decay, dropout 0.1, batch 256 x 512 tokens, 1M steps on BooksCorpus + Wikipedia. Not reproducible on a CPU; a small model on WikiText-2 is.

## Entry 2 - Implementation and gradcheck (2026-12-24)

Files: `bert.py` (model + manual backward), `data.py` (WikiText-2 download, vocab, NSP pairs, masking), `train.py`, `plot.py`, `pipeline.py` (driver for the Kaggle notebook), `test_gradcheck.py`. numpy only, no autodiff, no attention library. Encoder block code is adapted from `18_transformer/transformer.py` (paper 18): the attention/LayerNorm backward was reused, the new parts are the biases on all attention projections, GELU, learned position/segment embeddings, embedding LayerNorm, the MLM gather + transform + tied decoder, and the pooler/NSP head.

**Model.** 4 layers, hidden 128, 4 heads (d_k 32), FFN 512, GELU (tanh approximation, as in the released BERT code), post-LN, dropout 0.1, init N(0, 0.02). 1.87M parameters (8000-word vocab, max length 64). MLM logits are computed only at the masked positions (about 15% of tokens), which keeps the output softmax cheap.

**Deviations from the paper, on purpose.**
- Word-level lowercase vocab of 8000 (top frequent words in WikiText-2 train, 9.5% of train tokens map to `[UNK]`) instead of 30k WordPiece. The BPE paper (25) is not merged, and a tokenizer is not the point of this paper. `[UNK]` positions are never chosen for masking.
- Sentences are split at `.`, `!`, `?` tokens of each WikiText paragraph; A is a sentence, B is the next sentence of the same paragraph (IsNext) or a random sentence from the whole train corpus (NotNext). The paper packs multiple sentences up to 512 tokens; here the pair is truncated to 64 tokens total. Pairs average about 50 tokens.
- Tiny scale (1.87M params, 3000 steps of batch 64, about 0.2M sentence pairs seen) versus 110M params and 1M steps of batch 256. Learning rate 7e-4 with 250 warmup steps and linear decay (paper: 1e-4 and 10k warmup) because the run is short. Gradient clip at 1.0 (not stated in the paper, present in the released code). AdamW weight decay 0.01 on matrices only.
- Learning-rate schedule is tied to the wall-clock budget as well as the step count: progress = max(step/steps, elapsed/budget), so a run that hits the deadline still finishes its linear decay instead of stopping at a high lr.

**Gradcheck** (`logs/gradcheck.log`). Float64, d=8, 2 layers, 2 heads, padded batch of 4 with segments, 7 masked positions, MLM + NSP loss, all 46 tensors, 30 random entries each, central differences, relative error with an absolute floor of 1e-8. Worst per-tensor median 1.5e-8, most medians 1e-9 to 1e-8. Passed on the first run, no backward bug to fix.
- The key-projection bias `bk` has an exactly zero gradient (adding a constant per query to every score does not change the softmax). The finite difference there is pure roundoff noise (about 1e-16/eps) and with the 1e-8 floor the relative error reads 4e-2, which is noise on a true zero. That check is done in absolute terms instead: analytic gradient below 1e-12 and finite difference below 1e-8. Same reasoning applies to the NSP tensors in the MLM-only variant (zero gradient, zero finite difference).
- Noise vs bug: repeated at eps 1e-3, 1e-5, 1e-7, worst median 8.9e-7, 1.1e-9, 1.3e-7. A truncation (eps^2) and roundoff (1/eps) bowl, not a flat floor.
- Negative controls (each must FAIL): attention backward without 1/sqrt(d_k) gives 0.36, wrong GELU derivative (drops the cubic term) gives 0.59, dropping the decoder-side gradient of the tied embedding gives 1.0. All caught.

**Local smoke (real WikiText-2 data path, 40-60 steps).** Mac was at load average 35 during this, so it ran at about 4.5 s/step (560 tokens/s); that number says nothing about Kaggle speed. After 60 steps the val MLM perplexity was 1549 (the unigram baseline on the same masked positions is 668), val NSP accuracy 0.51, so the model is still at the start of the typical plateau; no conclusion about learning can be drawn from this.

## Entry 3 - Full run (PENDING)

Full run is queued as a Kaggle CPU notebook (`tools/kaggle/queue/19_bert/`, kernel `srijan1upadhyay/pfs19-bert-cpu`): the main model (MLM + NSP) and a no-NSP ablation side by side, 3000 steps each, bounded by a 210 minute deadline. Not run when this entry was written. Results, curves (`figures/training_curves.png`), attention maps and the comparison with the unigram baseline get added here once the output is pulled. Known risk: lr 7e-4 and 3000 steps are an untuned guess; if validation MLM accuracy is still at the unigram level after 1000 steps, re-run with `--lr` changed (`pipeline.py` passes extra arguments through).

---

## Entry 4 — Kaggle full run results (2026-12-24)

Run `pfs19-bert-cpu` on the official Kaggle CPU account: main (MLM + NSP) and no-NSP ablation in parallel, 3000 steps each, about 153 minutes. Raw logs `logs/main.json`, `logs/noNSP.json`; figures `figures/training_curves.png`, `attention_main.png`, `attention_noNSP.png`.

| | val MLM ppl | val MLM acc | masked-token acc (80% [MASK] case) | val NSP acc |
|---|---|---|---|---|
| main (MLM+NSP) | 178.0 | 25.0% | 20.6% | 64.0% |
| no NSP | 166.6 | 26.1% | 21.6% | 47.1% (chance) |

Reading: both models learned well past the unigram level (7.8% MLM accuracy), so the pipeline and the manual backward are doing real work. NSP is learned (64% vs 47% for the model that never trains it), but at this scale it does not help MLM: the no-NSP model is about 1 point better, which matches later findings that NSP adds little. One seed, 3000 steps, 8k word-level vocab, WikiText-2, so I do not read the 1-point gap as a result. The lr (7e-4, untuned) did not stall, so the planned lr 3e-4 rerun was not needed. The wandb sync step on Kaggle failed, so the committed json is the source of truth.


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. RESULT PASS; three negative controls (scale, gelu, tie) are caught.
