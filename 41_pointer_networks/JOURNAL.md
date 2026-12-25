# 41 - Pointer Networks

Vinyals, Fortunato, Jaitly, NIPS 2015, arXiv 1506.03134. Category I (memory / graph / structured). Issue #36.
Everything is numpy with a hand-written backward. The paper PDF is local only.

---

## Entry 1 - Deviations first, then what I built (2026-12-24)

**Deviations from the paper (read these before any number):**
1. Scale. 128 hidden units, 64-d point embedding, 64-d attention (paper: 256 to 512 units, 1 layer), 6000 Adam steps of 64 sequences locally (Kaggle notebook: more steps, 2 seeds). The paper trains for far longer on up to 1M generated examples. Absolute accuracies are therefore lower than the paper's and must not be compared to its tables.
2. Optimiser: Adam lr 2e-3 with cosine decay to 10 percent and global grad-norm clip 2. The paper uses SGD lr 1.0 with clip 2 (and L2 init uniform [-0.08, 0.08]). I did not tune either.
3. Decoding is greedy argmax, no beam search (the paper uses beam search, and for TSP and hull it also filters infeasible beams). So invalid outputs are counted as errors here.
4. Ranges: hull trained on n in 5..15 and tested up to 50 (paper: mixed n 5..50 and separate 5/10/20/50/500 models). Sort trained on n 5..12, tested to 32 (sort is not a task in the paper; it is in the follow-up "Order Matters", I use it because it has an exact label and a clean length-generalisation story). TSP trained on n 5..8, tested to 10 (paper: n 5..20 with approximate labels from A1/A2/A3 solvers; here labels are exact by brute force over all (n-1)!/2 tours, the brief asked for exact solving, so n is capped at 10).
5. Labels are generated from the paper's own spec (points uniform in the unit square, hull as ordered indices, tour as ordered indices). Data is synthetic by the paper's definition; there is no real dataset for these tasks. The paper's Delaunay task is not built.
6. Output order conventions I picked: hull counter-clockwise starting at the leftmost point; TSP tour starts at city 1 and the direction with the smaller second city is the label (removes the 2-fold symmetry); sort ascending. Every sequence ends with END (position 0 of the input, an extra row [0,0,1]). The model must learn to stop, so output length is not given.
7. Decoder input is the embedded input row chosen at the previous step (for every head, including the fixed-vocab baselines, so the baselines get the same cheap trick and only the output layer differs). The paper's plain-LSTM baseline feeds the previous output symbol instead.
8. Fixed-vocab baselines have V = train n_max + 1 output ids (hull 16, sort 13, tsp 9). They are NOT masked to valid positions, so they can emit ids that do not exist at test time and cannot emit ids larger than V - 1: that is the limitation the paper is about.
9. Attention code (`attend`) is copied from 17_bahdanau_attention, but the cell is an LSTM (paper) not the GRU of 17.

**Model.** Encoder LSTM over (END row + n rows), decoder LSTM initialised with the encoder's final (h, c). Pointer head (Eq. 3): `u_j = v^T tanh(Ua e_j + Wa d)`, `p(next) = softmax_j(u)`. Hand backward: softmax-CE gives `dL/du = p - onehot` directly, then the same additive-attention backward as 17 (tanh, `dWa`, `dUa`, `dva`), then LSTM BPTT through the decoder, whose final carried `(dh, dc)` flows into the encoder's last step.
Three heads, same trunk: `ptr` (paper), `att` (LSTM + additive attention, context concatenated, softmax over the fixed vocab), `plain` (seq2seq LSTM, no attention).

**Tasks (tasks.py), all exact.** Hull: monotone chain, checked against scipy ConvexHull on 200 random sets (same vertex set). TSP: brute force over all tours starting at city 0 with first neighbour < last neighbour; checked equal to the min over all (n-1)! permutations at n=7.

## Entry 2 - Gradcheck (2026-12-24)

`test_gradcheck.py` (float64, central differences, best of eps 1e-4/1e-5/1e-6, 12 sampled entries per tensor, relative error with absolute floor 1e-6 in the denominator). Log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`.
All 7 configs pass on the first run, every parameter tensor (10 to 13 tensors per config): median relative error 4e-10 to 2e-9, max over any tensor 1.1e-6 (hull/sort/tsp x pointer head, hull/tsp x attention head, hull/sort x plain head).

Noise vs bug, eps sweep (hull, attention head, median over all tensors, eps from 1e-1 to 1e-10):
| run | eps 1e-1 ... 1e-10 | min |
|---|---|---|
| correct | 2e-4 2e-6 2e-8 6e-10 2e-9 2e-8 2e-7 3e-6 2e-5 2e-4 | 6.5e-10 |
| softmax Jacobian dropped (de = dal) | 4e-1 flat | 4.1e-1 |
| forget-gate gradient zeroed | 1e-2 flat | 1.5e-2 |
| decoder-to-encoder state carry cut | 1e-1 flat | 1.0e-1 |
The correct backward is a V (truncation error on the left, float rounding on the right). Every injected bug is a flat floor that eps does not move. A fourth control (forget-gate bug on the pointer head, TSP) gives max error 1.0. All four caught.
No bugs found in the backward; the only tuning needed in the check itself was setting random non-zero biases, otherwise forget/output biases are constants and several paths have tiny gradients.

## Entry 3 - Partial local result, hull only (2026-12-24)

Honest status: the Mac got overloaded by other jobs and the lead moved all compute to Kaggle. What exists locally is `python run_grid.py --tag local --steps 6000 --seeds 1 --wandb` cut after its first two jobs: **hull with the pointer head and hull with the fixed-vocab attention head, one seed each, 6000 steps** (`logs/local_hull_{ptr,att}_s0.json`, stdout `logs/local_run.log`, figures `figures/local_*`, table `logs/local_summary.md`). The plain-LSTM head and the sort and TSP tasks were killed or never started. The full 3 x 3 x 2 grid is in the Kaggle notebook and has NOT run yet.

Exact match % (token accuracy % in brackets), 200 fixed test instances per length, greedy decoding, train n 5..15:

| head | n=5 | n=10 | n=15 | n=20* | n=30* | n=40* | n=50* |
|---|---|---|---|---|---|---|---|
| Ptr-Net | 88.0 (94.3) | 82.5 (91.7) | 79.0 (89.9) | 64.5 (84.1) | 46.5 (73.2) | 37.0 (68.8) | 28.0 (63.6) |
| LSTM+attention, V=16 | 87.5 (94.6) | 79.5 (89.8) | 75.0 (88.2) | 2.0 (28.9) | 0.0 (10.6) | 0.0 (7.4) | 0.0 (4.2) |
(* = longer than any training instance.)

What it shows: inside the training range the two heads are close (pointer 79.0 vs 75.0 at n=15, one seed, 200 instances each, so about a 3 to 4 point standard error: not a real gap). Beyond n=15 the fixed-vocabulary head falls off a cliff, because it has no output id above 15 and can only guess among 16 ids, while the pointer head degrades smoothly (64.5 at n=20, 28.0 at n=50). That matches the paper's claim that the output vocabulary of a pointer network grows with the input.
What it does not show: nothing about sort or TSP, nothing about the plain LSTM baseline, no seed variance, no beam search, no comparison to the paper's absolute numbers (different scale and optimiser, see deviations). The fixed-vocab head here is also given the cheap decoder-input trick (deviation 7), so a plain seq2seq would likely be weaker in-distribution than shown.
Qualitative: `figures/local_qualitative_hull.png` shows exact hulls at n=10, 15, 30 and one miss at n=50, with the pointer distribution per output step. Inside the range the pointer rows are sharp; at n=50 several rows are diffuse, which is where the errors come from.

Smoke: `run_grid.py --smoke` ran all 9 arms (30 steps, wandb offline, every code path including evaluation at all lengths) with exit 0; each run logged 32 or 33 distinct wandb keys (loss, token accuracy, attention entropy, four grad norms, clip scale, weight norm, update ratio, lr, n, T, throughput x2, timings x2, elapsed, eval exact/token per range, eval seconds, exact per length, weight histogram).

Notebook dry run: whole notebook executed end to end on a tiny grid (gradcheck and pip stages stubbed out) with exit 0. Bugs found on the way, all in my own scripts: `figures.py` crashed when one head had no runs (used a stale loop variable) and the TSP table row was malformed; `wandb sync --sync-all` is removed in wandb 0.32 so the notebook uses `wandb sync --yes`.
Results from the Kaggle run (3 tasks x 3 heads x 2 seeds) get added as Entry 4 after the lead pulls them.

## Entry 4 - Kaggle run, results (2026-12-24)

Entry 3 above (hull only, local) is superseded for numbers. Deviations first: 2 seeds per cell (seeds 0 and 1), greedy decoding with no beam search, the scale and optimiser deviations of entry 1 (128 hidden units, Adam, 4 to 11 minutes per run), tasks generated from the paper's own spec. All 24 runs finished their step budget with no deadline cut. Logs `logs_kaggle/` (per-run json, `kaggle_summary.md`), figures `figures_kaggle/`. Gradcheck passed in the notebook (correct code dips below 1e-7, all injected bugs stay above 1e-4).

Exact-match % (token accuracy in brackets), mean of 2 seeds, `*` = longer than training:

| task | head | in range (largest n) | first length beyond training | longest tested |
|---|---|---|---|---|
| hull (train n 5..15) | Ptr-Net | 77.2 (n=15) | 65.8 (n=20*) | 26.2 (n=50*) |
| | LSTM+attention, fixed vocab | 76.0 (n=15) | 2.2 (n=20*) | 0.0 (n=50*) |
| | LSTM seq2seq, fixed vocab | 5.5 (n=15) | 0.0 | 0.0 |
| sort (train n 5..12) | Ptr-Net | 79.8 (n=12) | 48.3 (n=16*) | 0.0 (n=32*, token acc 57.8) |
| | LSTM+attention, fixed vocab | 57.5 (n=12) | 0.0 | 0.0 |
| | LSTM seq2seq, fixed vocab | 0.2 (n=12) | 0.0 | 0.0 |
| tsp (train n 5..8) | Ptr-Net | 48.0 (n=8) | 30.5 (n=9*) | 17.2 (n=10*) |
| | LSTM+attention, fixed vocab | 6.8 (n=8) | 0.0 | 0.0 |
| | LSTM seq2seq, fixed vocab | 4.2 (n=8) | 0.0 | 0.0 |

What it shows: the pointer head is the only one that keeps working past the training length, on all three tasks. The fixed-vocabulary heads cannot emit ids above the training maximum, so they drop to 0 to 2 percent exact match immediately beyond it, which is the mechanism the paper argues. On TSP the Ptr-Net's valid tours are within 0.2 to 3.5 percent of the optimal length (ratio 1.002 at n=5 up to 1.035 at n=10) for the tours it gets valid; the baselines' length ratios are only computed on valid tours and are nan at n=9 and 10 because none are valid.
The plain seq2seq baseline is much worse than attention even inside the training range (hull n=15: 5.5 vs 76.0), so part of the Ptr-Net advantage over seq2seq is attention, not pointing. The attention baseline is the fair comparison for the pointing claim.

What it does not show: absolute accuracy at the paper's scale (smaller model, far fewer steps, greedy decoding), anything about n=500 hull, or variance beyond 2 seeds. Hull and TSP tour validity under greedy decoding is not enforced, so invalid outputs count as errors. The paper's Delaunay task is not built.
