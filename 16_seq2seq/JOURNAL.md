# 16 — Sequence to Sequence Learning with Neural Networks

Sutskever, Vinyals, Le. NIPS 2014. arXiv:[1409.3215](https://arxiv.org/abs/1409.3215).

Category D (RNN / sequence).

---

## Entry 1 — Read-ahead notes (2026-12-23)

Read abstract, Sections 1-3.3 headlines, training-detail bullets. Not yet read: Section 3.4-3.8 in full, tables.

- Model: encoder LSTM reads the source, final hidden state v is the only thing passed; decoder LSTM is a language model
  initialised with v, p(y|x) = prod p(y_t | v, y_<t), end-of-sentence symbol stops decoding.
- Paper's trick: **reverse the source sentence (not the target)**. Creates short-term dependencies between the first
  source words and first target words. Claimed to be one of the key technical contributions. Good ablation for the journal.
- Paper scale: 4-layer LSTMs, 1000 cells, 384M parameters on WMT'14 En-Fr. Not reproducible here.
- Uses uniform init in [-0.08, 0.08]; hard gradient-norm clipping (scale when norm exceeds threshold).
- Uses beam search decoding (beam sizes 1 and 2 already capture most of the gain per the paper).
- Plan: tiny real parallel corpus shared with 15 GRU and 17 Bahdanau so reversal / gating / attention comparisons
  are controlled. Dataset TBD and must be measured before caps are set.
