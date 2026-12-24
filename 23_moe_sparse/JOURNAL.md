# 23 — Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer

Shazeer, Mirhoseini, Maziarz, Davis, Le, Hinton, Dean. ICLR 2017. arXiv:[1701.06538](https://arxiv.org/abs/1701.06538).
Issue: #18. Category E. Files: `moe.py` (layer + LM, manual backward), `test_gradcheck.py`, `train.py`, `run_all.sh`, `plots.py`.

---

## Entry 1 — What was built (2026-12-24)

- Gate (Eq 3-5): H(x) = x Wg + N(0,1) * softplus(x Wn); G = softmax over the top-k entries of H, zero elsewhere. k = 2. Noise only in training; eval uses the clean logits.
- Experts: ReLU FFN d=64 -> 32 -> 64 each. Dense baseline: one FFN with 64 hidden units, so the expert FFN compute per token matches top-2 of size 32 (the gate matmul is extra for MoE).
- Importance loss: CV^2 of sum_x G(x). Load loss (Appendix A): P(x,i) = Phi((x Wg_i - kth_excluding) / softplus(x Wn_i)), load_i = sum_x P, loss = CV^2(load). Both weighted 0.1 when "balanced", 0 when "nobal".
- LM: embedding(64) -> GRU(64) -> h + MoE(h) -> GRU(64) -> softmax over the 4000-word vocab. Data: English column of the shared Europarl tsv (15_gru/data, 3-10 word sentences, 24,994 train / 2000 val / 2000 test), vocab from vocab.json (`<unk>` is a vocab entry and is scored). Perplexity = exp(mean NLL per token incl. `</s>`).
- Adam lr 2e-3, grad-norm clip 1, batch 64 sentences, best-val checkpoint, early stop patience 3, 16 minute training deadline.

## Entry 2 — Decisions

- The kth_excluding threshold is itself one of the H(x) entries, so the load-loss gradient goes back into H through the threshold as well as through the numerator and the noise scale. Treating it as a constant would be a bug against finite differences; the negative control in the gradcheck proves the check sees this.
- Gate Wg starts at N(0, 0.01), Wn at zero (the paper starts both at zero; exact zeros make top-k ties at eval).
- Phi uses stdlib `math.erf` element-wise, numpy has no erf.
- MoE only sees real tokens (padding removed before gating), so padding cannot distort importance or load.

## Entry 3 — Gradcheck (float64, `logs/gradcheck.log`)

Tiny model (V=17, d=6, 5 experts, k=2), padded batch, fixed noise, both balancing losses on, 30 random entries per tensor, abs floor 1e-8, tol 1e-5.
eps in {1e-3, 1e-5, 1e-7}: truncation error shrinks with eps, round-off grows as eps shrinks, so the best-over-eps median is the noise-free reading. Result: worst tensor median rel err 8.0e-9 (all 15 tensors incl. Wg, Wn, W1, b1, W2, b2 pass). Negative control (threshold gradient dropped on purpose): m_Wg and m_Wn flagged, so the test can fail.

## Entry 4 — Results (`logs/results_table.md`, `figures/`)

| run | experts | balance w | params | epochs | val ppl | test ppl | importance CV | load CV (hard) | dead experts |
|---|---|---|---|---|---|---|---|---|---|
| dense | 1 | - | 573,856 | 10 | 34.01 | 36.30 | - | - | - |
| moe4 | 4 | 0.1 | 582,816 | 9 | 32.30 | 34.85 | 0.030 | 0.010 | 0 |
| moe16 | 16 | 0.1 | 634,656 | 9 | 31.90 | 33.87 | 0.201 | 0.165 | 0 |
| moe64 | 64 | 0.1 | 842,016 | 8 | 32.01 | 34.11 | 0.790 | 0.774 | 2 |
| moe4_nobal | 4 | 0 | 582,816 | 15 | 32.47 | 35.55 | 0.855 | 0.668 | 0 |
| moe16_nobal | 16 | 0 | 634,656 | 14 | 31.77 | 34.09 | 2.882 | 1.964 | 6 |
| moe64_nobal | 64 | 0 | 842,016 | 12 | 32.46 | 34.54 | 5.086 | 5.095 | 43 |

Reading:
- MoE beats the dense baseline at equal expert compute: 36.3 -> 33.9 test ppl at 16 experts (-2.4). 64 experts is not better than 16 on this 200k-token corpus (34.1 vs 33.9), the corpus is too small to feed 64 experts.
- Collapse without balancing is clear and grows with expert count: at 64 experts without the losses, two experts take about 91% of routed tokens and 43 of 64 get nothing (importance CV 5.09). With the losses the same model has importance CV 0.79 and 2 dead experts. At 4 and 16 experts the losses give CV 0.03 / 0.20 versus 0.86 / 2.9.
- The balancing losses help perplexity only a little here (35.6 -> 34.9 at 4, 34.1 -> 33.9 at 16, 34.5 -> 34.1 at 64); the gain from them in this setup is mostly balance, not quality.
- 64 experts with weight 0.1 is still visibly uneven (CV 0.79) after 8 epochs; I did not tune the weight.

## Entry 5 — Caveats

- Epoch counts differ (8-15). Runs share a time deadline and a loaded Mac, and the balanced runs pay for the erf load estimator, so they got fewer epochs. Val ppl was still improving slowly in some runs; the comparison is at equal wall time, not equal steps.
- One seed per config, no error bars; differences below about 1 ppl should not be read as real.
- "Load CV (hard)" is token counts per expert at eval (no noise); the smooth load estimator only exists with noise, its training-time value is in wandb (`gate/load_cv_smooth`).
- First launch of the 7 runs crashed at the end (eval honoured the training deadline and divided by zero); fixed by giving eval its own 180 s stage limit, then all runs redone.
- wandb: project papers-from-scratch, group 23_moe_sparse, run offline then `wandb sync`; 7 runs, 25+ distinct keys on MoE runs (train/*, gate/*, val/*, test/*, histograms, table).
