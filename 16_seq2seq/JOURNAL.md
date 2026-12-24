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

---

## Entry 2 — Runs, the LR schedule deviation, reversal ablation (2026-12-24)

Setup (a deviation from the paper's scale): 2 stacked LSTM layers, 256 cells, 128-dim embeddings, plain SGD lr 0.7, clip 5, batch 64,
trained on 24,994 Europarl de-en pairs (3-10 words, top-4000 vocab), 30 epochs, single seed. The paper uses 4 layers x 1000 cells on 12M
WMT'14 sentences, so absolute BLEU here is tiny and only the forward vs reversed comparison means anything.

**LR schedule deviation (run1, discarded).** The paper halves the LR every half epoch from epoch 5 of 7.5. My first run copied that as
"halve every epoch from epoch 5" on a 30-epoch run, which drove the LR to ~0 by epoch 10. Loss froze at 4.24 and val BLEU ended at 2.0
(forward) and 0.0 (reversed). Logs are kept in `logs/run1_fast_decay/`. The rerun decays 2x every 3 epochs from epoch 18
(`--decay_start 18 --decay_every 3`). Only the rerun is reported.

Results (test set, BLEU, the corpus BLEU implemented in train.py):

| | forward | reversed source |
|---|---|---|
| greedy, 2000 test pairs | 5.54 | 6.05 |
| greedy, first 500 | 4.96 | 5.62 |
| beam 5, first 500 | 5.67 | 5.96 |

Reading: reversing the source gives about +0.5 BLEU on the full test set, in the direction the paper claims, but this is one seed
at a scale where the loss floor is high, so I will not call it confirmed. Beam 5 helps the forward model (+0.7 on 500) more than the
reversed one (+0.3). Figure: `figures/reversal_comparison.png`. Raw logs: `logs/train_{forward,reversed}.log`, `logs/test_bleu_*.json`.
Gradcheck (2 layers, float64): `logs/gradcheck.log`, passes.


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. All tensors OK (median 1e-9 to 4e-8). The script exited 1 only because sys.exit got a numpy bool; fixed to int.
