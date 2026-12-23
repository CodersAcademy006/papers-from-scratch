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
