# 40 - Neural Turing Machines

Graves, Wayne, Danihelka 2014, arXiv:1410.5401. Issue #35. Numpy only for the model and the backward pass through time (float64).

## Deviations first

1. **Compute: this entry has no Kaggle numbers yet.** The only trained results below are one preliminary local trial on the copy task (1 seed, run before the "no local training" rule came in, wandb was NOT on for it). The three-task comparison is in the Kaggle notebook (`tools/kaggle/queue/40_neural_turing_machine/`, not launched). Its results get appended as Entry 4 after the pull.
2. **Optimiser:** Adam (lr 2e-3) with a global gradient-norm clip of 10. The paper uses RMSProp (momentum 0.9) and clips each gradient derivative to [-10, 10].
3. **Initial memory is a fixed constant (0.01)**, initial head weights are a one-hot at location 0, initial read vector 0. The paper learns the initial memory bias.
4. **Add vector** a_t goes through tanh and the erase vector through a sigmoid (the paper leaves the add vector unconstrained). Key is linear, beta = softplus, g = sigmoid, shift = softmax over {-1, 0, +1}, gamma = 1 + softplus.
5. **Read after write inside one step:** the write head updates M_{t-1} to M_t, then the read head reads M_t; the controller sees r_{t-1} at the next step. One read head and one write head, N=128 locations, M=20 (paper size for copy), controller 100 units.
6. **Training lengths are shorter than the paper's and generalisation is tested on the paper's scale or beyond.** Copy: T in 1..20 in the notebook (1..10 in the preliminary local trial), tested up to T=100 (paper: up to 120). Repeat copy: T,R in 1..5 in the notebook (paper 1..10), tested up to 10x10. Associative recall: 2..6 items, tested up to 20 (paper trains up to 6 items too, items of 3 six-bit vectors). Repeat count is fed as R/10, not normalised to mean 0 and variance 1.
7. **Baselines:** (a) plain LSTM with hidden size chosen so the parameter count matches the NTM-LSTM (62.4k vs 62.3k); (b) in the notebook also an LSTM with 256 units. The paper's LSTM has 3 layers. One layer only here. (c) An extra model not requested by the paper's title: NTM with a feedforward (tanh) controller, which the paper also reports. It has only 13.3k parameters because it has no recurrent weights.
8. **One seed per configuration** in every run so far. The Kaggle plan is also one seed per config (budget). No variance estimate exists.
9. Data: no dataset. All three tasks are generated from the paper's own specification (`tasks.py`), batches are sampled fresh each iteration, so there is no train/test leakage by construction.
10. wandb is project papers-from-scratch, group 40_neural_turing_machine, offline unless a key exists. A local dry run of the notebook ran `wandb sync` and so uploaded the tiny dry-run runs (names starting `smoke_` and `kaggle_`, 6 to 22 steps) to that project. They are throw-away.

## Entry 1 - paper notes

Controller (feedforward or LSTM) emits head parameters. Read: r_t = sum_i w_t(i) M_t(i) (Eq. 2). Write: erase then add, M_t(i) = M_{t-1}(i)[1 - w_t(i) e_t] + w_t(i) a_t (Eq. 3-4). Addressing (Sec. 3.3): content weighting w^c = softmax(beta * cos(k, M(i))); interpolation w^g = g w^c + (1-g) w_{t-1}; circular convolution with a shift distribution s over {-1,0,+1}; sharpening w(i) = w~(i)^gamma / sum_j w~(j)^gamma. Content addressing alone fails when the stored vectors are random (the key has to be location-based for copy); the shift head lets the read pointer walk through memory one slot at a time, which is the "copy loop" the paper shows.

Easy-to-miss implementation details: the write head must address the memory before the write and the read head the memory after it; the sharpening step needs `(w~ + 1e-8)^gamma` or d/dgamma gives log(0) when a weight is exactly 0 after the shift; the cosine similarity needs an epsilon in both norms because the initial memory is nearly constant; w_{t-1} gets gradient from the next step's interpolation, so both head weight vectors carry a gradient backwards through time next to the memory and the LSTM state.

## Entry 2 - implementation and gradcheck (2026-12-24)

`ntm.py`: NTM class (LSTM or feedforward controller, optional memory so the same code is the plain LSTM baseline), `addr_fwd`/`addr_bwd` for the full addressing pipeline, manual BPTT, Adam. `tasks.py`: copy, repeat copy, associative recall. `test_gradcheck.py` (log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`).

Setup: tiny models (H=6, N=8, M=5, T=6, B=3), weights and biases perturbed by 0.3 N(0,1) so gates, shifts, sharpening and erase all carry signal; 20 random coordinates per tensor, median relative error with an absolute floor of 1e-7 in the denominator.

Result: every tensor of all three model kinds passes. Worst tensor median relative error: NTM-LSTM 3.5e-9 (eps 1e-4), 3.0e-8 (1e-5), 4.2e-7 (1e-6); NTM-feedforward 2.4e-9, 1.9e-8, 1.5e-7; LSTM 1.2e-9, 4.0e-9, 5.3e-8. The eps sweep is U shaped: error 2e-5 at eps 1e-2 (truncation), minimum near 1e-4, rising to 7e-6 at 1e-7 (round-off). A bug stays flat in such a sweep. Pass rule: below 1e-6 at eps 1e-4, 1e-5, 1e-6 for every tensor plus a U shape.

Negative controls (backward bug injected, the same check must fail, all caught): drop the gamma gradient in the sharpening step, worst error 5.8e-3; zero the shift gradient, 1.3e-1; stop the memory gradient from flowing to earlier steps, 5.9e-1. The gamma bug is the quietest one, which is expected: gamma only changes how peaked the weights are.

The initial memory M0 is a fixed constant and is not part of the gradient check. numpy with Accelerate on this Mac prints spurious "invalid value in matmul" RuntimeWarnings from `da @ Wc.T`; all gradients are finite and the check passes, so these are the known false-positive FP flags. Not suppressed.

## Entry 3 - preliminary local trial, copy task only (2026-12-24)

Not a Kaggle run, not wandb-logged, 1 seed, 4000 iterations x batch 16, lr 2e-3, trained on T in 1..10 (so far less than the paper's 1..20), N=128, M=20. Raw logs `logs/local_copy_*_s0.json` (per-100-iteration histories with 37 metric keys, the generalisation sweep), table `logs/local_copy_table.md`, figures `figures/local_copy_curves.png`, `local_copy_generalisation.png`, `local_copy_heads.png`, `local_copy_samples_{train,long}.png`.

Bit errors per sequence on a fresh test batch of 32 (sequence accuracy in brackets), trained on T up to 10:

| model | T=10 | 20 | 30 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|---|
| LSTM, 62k params | 14.0 (0.00) | 62.7 (0.00) | 108 (0.00) | 153 (0.00) | 240 (0.00) | 318 (0.00) | 402 (0.00) |
| NTM, LSTM controller, 62k | 0.0 (1.00) | 0.2 (0.94) | 15.1 (0.12) | 51.5 (0.00) | 129 (0.00) | 208 (0.00) | 286 (0.00) |
| NTM, feedforward controller, 13k | 0.0 (1.00) | 0.0 (1.00) | 0.0 (1.00) | 0.0 (1.00) | 0.3 (0.97) | 3.3 (0.75) | 10.1 (0.28) |

What it shows: in this single run the plain LSTM does not even fit the training range (14 bit errors at T=10, the largest training length) while both NTMs copy the full training range exactly, so the memory is doing the work. The NTM generalises beyond the training range: 2x the training length (T=20) is solved by both (LSTM controller 0.2 errors, feedforward 0.0), the feedforward NTM stays exact up to T=40 (4x) and is still 28% fully correct at T=100 (10x). The LSTM-controller NTM degrades earlier (T=30: 15 errors). The write/read weight plot (`local_copy_samples_long.png`) shows the mechanism: both heads walk through memory with a sharp one-slot-per-step shift for the feedforward NTM at T=80 (a clean diagonal in write, then the same diagonal in read). The LSTM-controller NTM writes the 80 items cleanly, but its read head loses the pointer around step 110 and jumps, which is where its errors start.

What it does NOT show: only 1 seed, no variance; the LSTM got the same 4000 iterations, so a longer-trained or larger LSTM was not tried here (the notebook adds a 256 unit LSTM); the LSTM-controller NTM being worse than the feedforward one on long sequences may be seed luck or under-training and is not established. Repeat copy and associative recall have no results yet.

## Entry 4 - Kaggle run (TO FILL after the pull)

Notebook `pfs40-ntm-cpu.ipynb`: copy (T 1..20, 8000 iterations, 50% of the deadline), repeat copy (6000, 25%), associative recall (6000, 25%), each with NTM-LSTM, NTM-feedforward, LSTM (param-matched) and LSTM-256, one seed, 4 parallel processes, 120 minute deadline checked inside the training loops (a run that hits it stops, reports `iters_done`, and still does its generalisation sweep). Fill in: tables from `logs/kaggle_*_table.md`, figures `figures/kaggle_*`, any run that stopped early, wandb link.

## Entry 5 - Kaggle run, results (2026-12-24)

Entry 4 above is the superseded placeholder. Deviations first: ONE seed per cell (seed 0), so every number is a single run, no variance; the tables say "mean over seeds" but n=1. All 12 runs finished their iteration budget with no deadline cut (copy 8000 iterations, repeat copy 6000, associative recall 6000). Training ranges: copy up to length 20, repeat copy up to 5, associative recall up to 6 items; tests go longer. Logs `logs_kaggle/`, figures `figures_kaggle/` (curves, generalisation, head traces, samples). Gradcheck passed in the notebook.

Bit errors per sequence (sequence accuracy in brackets):

Copy, test length 20 / 40 / 100:
| model | 20 | 40 | 100 |
|---|---|---|---|
| LSTM 256 | 23.1 (0.00) | 118.5 (0.00) | 369.6 (0.00) |
| LSTM param-matched | 39.9 (0.00) | 128.9 (0.00) | 385.8 (0.00) |
| NTM feedforward controller | 0.0 (1.00) | 0.0 (1.00) | 0.0 (0.97) |
| NTM LSTM controller | 0.0 (1.00) | 0.0 (1.00) | 60.8 (0.00) |

Associative recall, test item counts 2 / 6 / 20: only the NTM with LSTM controller is exact at every length (0.0 errors, 1.00 accuracy at all lengths 2 to 20); the NTM with feedforward controller and both LSTMs solve 2 items and fail at 4 and beyond (4.8 to 8.9 bit errors per sequence, near 0 accuracy).

Repeat copy: LSTM 256 solves only the shortest settings ((2,2) 1.00, (4,4) 0.88); the feedforward NTM is better at (4,4), (6,4) and (6,6) (accuracy 0.44, 0.53, 0.06) but nobody solves (8,8) or (10,10); the LSTM-controller NTM fails except (2,2).

What this shows: with the copy task the NTM generalises from length 20 training to length 100 (feedforward controller 0.97 sequence accuracy at 100), while both LSTMs fail past length 15, the paper's headline claim. Associative recall also separates the NTM-LSTM from the rest.

What this does not show: that the result is robust. One seed. The LSTM-controller NTM fails copy at length 100 yet is the only model that solves associative recall, while the feedforward NTM does the reverse; with one seed this could be seed luck or optimisation luck, not a controller effect. Repeat copy is not solved by any model in the harder cells, unlike the paper. Parameter counts differ (NTM-ff 12.9k, LSTM 61.6k, LSTM-256 272.9k, NTM-LSTM 61.6k), so LSTM-256 is a fairer capacity-matched LSTM baseline than the 61k one.
