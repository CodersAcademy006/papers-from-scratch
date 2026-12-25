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


---

## Entry 2 - Why Reber never solved, and the fix (2026-12-25)

**Deviation first.** The first sweep (logs/results_batch_update_old.json, 18 trials x 60k sequences) trained with ONE weight
update per sequence, summing the truncated gradient over the whole string (batch-per-sequence SGD). The paper does
ONLINE learning, one weight update per time step (Sec 5 intro: "We always use online learning"; A.20/A.24: "time t's
contribution to w's update"), with ds/dw carried forward by the truncated RTRL recursions A.23/A.25. That is the cause. Everything else
already matched Sec 5.1.4: 7 in / 7 out, 4x1 (264 weights) and 3x2 (276 weights), output layer fed by cells only, gate
biases, weights in [-0.2, 0.2], output-gate biases -1,-2,-3(,-4), g in [-2,2], h in [-1,1], lr 0.1/0.2/0.5, no forget gate,
256 train / 256 disjoint test strings, success = most active outputs equal the legal next symbols for all symbols of
all train and test strings.

**Diagnosis (measured).** Per-position accuracy of the old code on the test set, 3x2 and 4x1, 25k-100k sequences: the symbol
after the inner string (the one that needs the remembered T/P) stayed at 0.41-0.51 (chance), inner-grammar symbols
0.89-0.99. Cell states had drifted to |s| of 15-35, so h(s) was saturated and h'(s) is about 0, which kills the gradient that
would have to teach the cells to hold T vs P (the internal state drift of Sec 4.8). With per-step online updates the
same architecture reaches 1.0 at the T/P position for some seeds (logs/diag_online_seeds.log, lr 0.5, 3x2: seeds 1 and 3
at 57k sequences, seed 1 of the 45 s run at 49k; seed 3 had every position at 1.0 on the test set; seeds 0 and 2 did not).

**Fix.** `lstm.rtrl()` implements the online rule. It is checked against the old truncated-BPTT gradient with frozen
weights: max abs difference 5.6e-17 (float64). `run_experiment.py` now calls it, trials run in a process pool.

**Gradcheck (logs/gradcheck.log, figures/gradcheck_summary.png).** float64, central differences, 25 random entries per
tensor, relative error with floor 1e-8. At eps 1e-6 all tensors have median error <= 5.6e-7. The eps sweep over 1e-1..1e-10
is V shaped (worst median 2e-3 at 1e-1, minimum about 1e-9 near 1e-4, 1e-3 at 1e-10 from rounding). Negative controls, both caught:
CEC error not accumulated (worst median err 0.85) and wrong g' factor (0.50); a third control breaks the RTRL recursion
carry (rtrl-vs-BPTT diff 0.20). The numeric reference holds y(t-1) fixed, which is the paper's truncation, so this checks
the truncated gradient, not the full BPTT gradient.

**Local numbers (Mac, single trials, NOT the result).** logs/results_smoke.json (same content as results_smoke_40k.json):
4x1 lr 0.5 seed 0 test symbol acc 0.904 and 3x2 lr 0.5 seed 0 0.944 after 40k sequences, not solved, 19 wandb keys per row.
A 3000-sequence smoke of both code paths exits 0 in 3 s. Success is seed dependent in my runs and slower than the paper's
Table 1 (8440-39740 sequences); the cause of that gap is not established.

**Not established.** Whether 18 trials at up to 150k sequences reach the paper's near-100 percent success rate. The
Kaggle run decides it; README stays unticked until it exists.


---

## Entry 3 - Kaggle result: 0 of 18 trials solved Reber (2026-12-25)

**Deviations first.** Kaggle CPU kernel pfs14-lstm-reber-cpu (4 cores, 80 min, wandb offline, gradcheck stage passed on Kaggle too).
Cap 150k sequences per trial instead of the paper's per-trial stopping at success (Table 1 solves in 8440-39740 sequences).
18 trials = 2 architectures x 3 learning rates x 3 seeds, one train/test set per seed. Success rule is the strict paper one:
every symbol of all 256 train and all 256 test strings predicted right. Raw: logs_kaggle/results.json (per trial curves),
logs_kaggle/kaggle_run.log, figures in figures_kaggle/ (learning_curves.png, sequences_to_solve.png, gradcheck_summary.png).
The trailing `wandb sync` step failed with "No API key" (offline runs only, zipped on Kaggle, not committed); training is unaffected.

**Result. Success rate 0/18 (paper: 97-100 percent).** By config (3 seeds each), final test symbol accuracy:

| arch (weights) | lr 0.1 | lr 0.2 | lr 0.5 |
|---|---|---|---|
| 4 blocks x1 (264) | 0.973 / 0.974 / 0.862 | 0.966 / 0.967 / 0.841 | 0.946 / 0.907 / 0.723 |
| 3 blocks x2 (276) | 0.981 / 0.942 / 0.973 | 0.950 / 0.999 / 0.957 | 0.934 / 0.969 / 0.913 |

Mean per arch: 4x1 0.907, 3x2 0.957. Only one trial (3x2, lr 0.2, seed 1) went above 0.99 (0.9991 at 150k, in the last stretch of the run),
and it still was not a full success. Most trials sit on a plateau near 0.97 (or 0.83-0.84 for the weak seeds) for 100k+ sequences.
The local diagnosis from Entry 2 (seeds that reach 1.0 at the T/P position at about 50-57k sequences) did not carry over: with 3 seeds
per config none solved the whole set.

**What this shows.** The online RTRL implementation is gradient-correct (gradcheck) and learns the inner grammar (about 0.97 symbol accuracy),
but in 18 trials at up to 150k sequences it does not reproduce the paper's success rate or speed. The 0.97 plateau is consistent with the
T/P symbol staying near chance, as seen in the Entry 2 diagnosis, but I did not log per-position accuracy in the Kaggle run, so that is inferred.

**What is NOT shown.** Why we fall short is not established. Candidates, none tested: a detail of the paper's init or biases that I read differently,
the exact train/test set construction, an eval rule difference, or more seeds being needed (the paper reports per-trial runs until success, so
a seed-level difference could hide a difference in set size or stopping). No ablation was run. The adding problem and temporal order
experiments (Sec 5.2+) were not run. README line stays unticked: the task is not solved at a meaningful rate.


---

## Entry 4 - Success criterion checked, diagnosis of the 0.97 plateau, rerun prepared (2026-12-25)

**Deviations first.** No change to the model, the learning rule or the hyperparameters. Added per-context accuracy logging to
`run_experiment.py`, 5 seeds per config instead of 3 (30 trials), and a guard so trials that would start after the deadline are skipped.

**Was the criterion wrong? No.** Sec 5.1.3 of the paper says a trial succeeds if "the output unit(s) corresponding to the possible
next symbol(s) is(are) always the most active ones", on all train and all test strings. `accuracy()` implements exactly that
(the |valid| most active outputs equal the valid set), so argmax on a 50/50 symbol is not the problem. The 0.3 threshold I was
asked to check is not in this paper. Other settings match Sec 5.1.4: 4x1 = 264 and 3x2 = 276 weights, init in [-0.2, 0.2], output gate
biases -1, -2, -3 (-4 for the fourth block of 4x1; the paper does not give it), lr 0.1/0.2/0.5, 256 train / 256 disjoint test strings, no output bias.

**Measured diagnosis (local, 3x2 lr 0.5 seed 1, 40k-90k sequences).** Test symbol accuracy sits at 0.969 and is frozen to every digit
from 60k to 90k sequences. The T/P prediction at the second-last position is 1.0. All the errors are one context: the symbol after
the first X of an inner string (valid set {S, X}) is wrong in 144 of 144 cases, i.e. the net answers {T, V} as if it were the second X.
Telling the two apart needs one step of memory of the previous symbol. Two variants did not help over 90k sequences:
multi-hot targets (0.938, T/P at chance) and negative input-gate biases (0.958, 65 of 144 wrong). Cause not established; the stall
looks like a dead gradient, not a slow one.

**Rerun.** `tools/kaggle/queue/14_lstm_reber2`: same six configs, 5 seeds, logs `acc_ctx_*` and `worst_ctx` per trial so the plateau
is attributed to a context in every trial. Expected outcome, honestly: the criterion was not the blocker, so I expect the success rate to
stay far below the paper's; the rerun adds seeds and per-context evidence, not a fix.

**Gradcheck** (float64, logs/gradcheck.log) re-run: PASS, same numbers as Entry 2. **Not established:** why the first-X context stalls.
