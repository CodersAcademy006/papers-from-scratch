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

## Entry 5 - Kaggle rerun: 1 of 16 trials solved (2026-12-25)

Kaggle CPU `pfs14-lstm-reber2-cpu`, notebook status ERROR (a notebook stage timeout), but `results.json` was written with the trials that finished. Files: `logs_kaggle_v2/results.json`, `results_smoke.json`, `kaggle_run.log`; figure `figures_kaggle_v2/gradcheck_summary.png`.

Deviations first: **only 16 of the 30 planned trials finished.** The run needed more than the 119 min deadline plus its 10 min margin (the build estimate of about 70 min was wrong), and the driver was killed by the stage timeout (`TimeoutExpired ... 7763 seconds` in the log), so 14 trials never ran. Finished: 4-1 architecture (264 weights) with lr 0.1, 0.2, 0.5 at 5 seeds each, plus one 3-2 trial at lr 0.1. No 3-2 trials at lr 0.2 or 0.5 ran. wandb did not sync (no API key). Success criterion as in the paper (Sec 5.1.3, outputs for legal successors are the most active ones on train and test strings; Entry 4 checked it).

Results (final test symbol accuracy per seed):
- 4-1, lr 0.1: 0.973, 0.974, 0.862, **1.000**, 0.973. One solved (seed 3, solved at 33,000 sequences).
- 4-1, lr 0.2: 0.966, 0.967, 0.840, 0.914, 0.956. None solved.
- 4-1, lr 0.5: 0.946, 0.907, 0.723, 0.972, 0.973. None solved.
- 3-2, lr 0.1 (1 trial): 0.981, not solved.

So **1 of 16 trials solved the task, against the paper's 97 to 100 percent**, and it is the first solved trial on Kaggle (one local seed also solved earlier). Most runs plateau near 0.97 and run to the 150,000-sequence cap. The solved trial shows the code can learn the grammar; it does not show the paper's success rate.

What I found about the plateau (diagnosis by a separate debug pass, local, one seed, 3x2 lr 0.5; not repeated on Kaggle):
- No bug: grammar table, targets, and the truncated gradient path match the paper; gradcheck passes. After the second X the valid set is {T,V}; after the first X it is {S,X}.
- The network does tell the two X contexts apart (hidden features differ by about 0.9).
- The stuck context is the symbol after the first X. There the output units for S and X have pre-activation about -13 to -14, so the logistic slope is about 5e-5 to 5e-4 against a 0.25 maximum. Their error signal is close to zero, so the context stays wrong (144 of 144 cases). The output weights `Wo` had grown to about 20 at lr 0.5.
- Untruncated BPTT (checked against finite differences, worst relative error 2e-3) did not resolve the context either, so truncation is not the cause.

Not tested: a bounded or smaller `Wo` init, or lr decay, as a fix. The Kaggle lr 0.1 runs also plateau near 0.97, so lowering lr alone is unlikely to help. Why one lr 0.1 seed escaped the plateau is not established.

## Entry 6 - ablation and 1M-sequence run (issue #9)

numba port checked against numpy. 150k ablation, solved of 150: paper rule 35, de-duplicated strings (our old data) 11, per-sequence update 15, cross-entropy 12.
1M run, paper rule, solved of 30: 3x2 lr .1 8, lr .2 18, lr .5 15; 4x1 lr .1 7, lr .5 3; total 51/150. Bar (3x2 >= 90% at some lr) missed: best 60%. Partial. Cause of the remaining stalls not established.
