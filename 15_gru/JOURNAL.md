# 15 — Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation (GRU)

Cho, van Merrienboer, Gulcehre, Bahdanau, Bougares, Schwenk, Bengio. EMNLP 2014. arXiv:[1406.1078](https://arxiv.org/abs/1406.1078).

Category D (RNN / sequence).

---

## Entry 1 — Read-ahead notes (2026-12-23)

Read Section 2 (encoder-decoder, hidden unit), Section 4.1 setup. Not yet read: Appendix A (exact decoder equations),
Section 4.2-5 analysis. Re-read the appendix before implementing.

- Eq 5-8, the unit: r = s(W_r x + U_r h_prev); z = s(W_z x + U_z h_prev);
  h_new = z * h_prev + (1 - z) * h_tilde; h_tilde = tanh(W x + U (r * h_prev)).
  NOTE the orientation: z gates the OLD state (z=1 keeps h_prev). Many modern codebases write the opposite
  (1-z)*h_prev + z*h_tilde. Numerically equivalent after relabelling, but I follow the paper literally.
- Encoder-decoder: encoder final state is the summary c. Decoder state h<t> = f(h<t-1>, y<t-1>, c) and
  P(y_t | ...) = g(h<t>, y<t-1>, c): c is fed at EVERY decoder step, not only used to initialise the state.
- Training objective Eq 4: max mean log p(y|x); paper trains on phrase pairs, not sentences, for SMT rescoring.
- Paper setup: 1000 hidden units, 500-d word embeddings, output via a maxout layer, Adadelta. Far too large here.
- Scope idea (no 348M-word corpus): small real parallel task on CPU, reuse for 16 Seq2Seq and 17 Bahdanau so the
  three papers share data and the comparison is controlled. Dataset still to be chosen and measured.


## Entry 2 — Implementation and first full run (2026-12-24)

Re-read Appendix A before writing code. Two things in the equations that are easy to get wrong:
- Encoder candidate: tanh(W e(x) + U (r * h_prev)), reset gate BEFORE the U matmul.
- Decoder candidate: tanh(W' e(y) + r * (U' h_prev) + C c), reset gate AFTER the U' matmul. The paper prints them differently, so I kept both literally.
- c is fed to the decoder gates, the candidate AND the output maxout, at every step. Output is maxout (pool 2), then G = Gl Gr (low rank), then softmax. No biases anywhere, as printed.

**Data.** No 348M-word corpus on a laptop, so I built a small real one shared by 15, 16 and 17: Europarl v7 de-en, sentence pairs with 3-10 words on both sides, lowercased, regex-tokenised, duplicates dropped. 28,994 pairs: 24,994 train, 2,000 val, 2,000 test. Top-4000 words per side, source coverage 91.95%, target 96.11% (the rest become `<unk>`). `prep_data.py` regenerates it from the Europarl files. German to English.

**Gradcheck.** Manual BPTT through encoder, padded source, decoder and maxout checked against central differences in float64, padded source and target included. All 24 tensors pass, medians 1e-11 to 2e-7 (`logs/gradcheck.log`). First attempt looked like it failed with medians around 1e-3 for the gates. That was not a backward bug: with init-scale weights the gate gradients are about 1e-6 and float64 finite-difference noise swamps them. Bigger test weights fixed it, which is why the test perturbs weights by 0.5.

**Run.** H=256, E=128, Adadelta (rho 0.95, eps 1e-6, as in the paper), grad-clip 5, batch 64, 25 epochs, about 22 s per epoch on the Mac CPU. Val BLEU (greedy, 500 val pairs) climbed 2.6 at epoch 2 to 11.1 at epoch 25. Held-out TEST BLEU 10.35 on all 2,000 test pairs (`logs/test_bleu.json`). Train loss went 8.29 to 1.86 per token. Curves in `figures/training_curves.png`, wandb run `gru-nmt`.

**What the outputs look like.** Short, common sentences come out fine ("( the president cut the speaker off )"). Names and numbers become `<unk>` ("mr <unk> : <unk> votes ."), and meaning drifts on longer ones ("how many should we be <unk> for this ?"). That is what a 25k-pair model with a 4000 word vocab should do.

**Deviations from the paper.** Scale (H 256 vs 1000, 25k pairs vs 348M words), task (full-sentence translation BLEU vs phrase-pair rescoring inside Moses), word-level 4000 vocab instead of the paper's, gradient clipping added, greedy decoding. Not reproduced: the phrase-table rescoring, the phrase-representation figures.
