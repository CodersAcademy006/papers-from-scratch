# 14 — Long Short-Term Memory

Hochreiter & Schmidhuber. Neural Computation 9(8), 1997. PDF (local, gitignored): CMU course copy of the full 32-page paper;
original host www.bioinf.jku.at/publications/older/2604.pdf returned no file when fetched on 2026-12-23.

Category D (RNN / sequence).

---

## Entry 1 — Read-ahead notes (2026-12-23, while 12_yolo trains on Kaggle)

Read Section 4 (4.1-4.8) and Appendix A.1 (forward pass, truncated derivatives). Not yet read: Section 5 experiments
(Reber grammar, adding problem, temporal order), Appendix A.2. Re-read before implementing.

Things that are easy to get wrong because they differ from the LSTM everyone codes today:
- **There is no forget gate in this paper.** Cell state is s(t) = s(t-1) + y_in(t) * g(net_c(t)) (a pure constant error
  carousel). Forget gates came later (Gers et al. 2000). Implementing the textbook modern LSTM would be a different paper.
- Squashing functions: gates f = logistic; h(x) = 2/(1+e^-x) - 1 (range [-1,1]); g(x) = 4/(1+e^-x) - 2 (range [-2,2]).
- Cell output y_c = y_out * h(s_c). Gates read y(t-1) of all non-gate units, so recurrence is through previous outputs.
- Learning is a hybrid: truncated BPTT + RTRL. Error is cut once it leaves a cell through net_c, net_in or net_out
  (partials of those wrt y_u(t-1) are set to 0), and only flows indefinitely back through s_c (the CEC).
  So the gradient is deliberately NOT the exact BPTT gradient. Gradcheck must compare against a truncated reference,
  not finite differences of the full network. Plan: finite-diff on a version where the truncation is implemented by
  stop-gradient on the gate/cell inputs, so analytic and numeric agree by construction.
- Memory cell blocks share input/output gates (4.4). Abuse problem fix: negative output-gate bias (4.7). Input gate
  bias toward zero against internal state drift (4.8).
- Update complexity O(W) per step; local in space and time.
- Natural first experiment: embedded Reber grammar (Experiment 1) and the adding problem, both generatable offline, no
  external data needed.
