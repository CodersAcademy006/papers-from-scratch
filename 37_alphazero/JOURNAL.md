# 37 - Mastering Chess and Shogi by Self-Play (AlphaZero)

Silver et al, 2017, arXiv 1712.01815. Category H (RL). Issue #32. Paper PDF is local only (gitignored).
Game: Connect-4 (6x7). Everything is numpy, the network backward is by hand. Status: local run done (1 seed, 10 iterations, a smoke-sized budget), the 2-seed Kaggle run has since run (Entry 6 at the end), so earlier local numbers below is a local, single-seed, noisy number.

---

## Entry 1 - What the paper says and what I built (2026-12-24)

Paper core (Eq. 1): one net `(p, v) = f_theta(s)`; MCTS guided by it returns visit-count policy `pi`; self-play game outcome `z` in {-1, 0, +1};
`l = (z - v)^2 - pi^T log p + c ||theta||^2`.
Search: each simulation walks from the root, at each node picks the move with low visit count, high prior and high value (PUCT: `argmax Q + c_puct * P * sqrt(sum_b N_b) / (1 + N)`), expands the leaf with the net, backs the value up the path.
Training details used by the paper: Dirichlet noise on the root priors (alpha = 0.03 Go, 0.15 shogi, 0.3 chess, "scaled in inverse proportion to the number of legal moves"), moves sampled proportional to root visit counts, 800 simulations, SGD lr 0.2 stepped down. No symmetry augmentation for chess and shogi because the rules are asymmetric; AlphaGo Zero used the 8 board symmetries.

What I built (all in `37_alphazero/`):
- `connect4.py` bitboard rules for any H x W (4 in a row), perft, exact solver.
- `nn.py` policy-value net: 84 inputs (2 planes: stones of the player to move, opponent stones) -> dense 128 -> 2 residual blocks (`h = relu(h + relu(hA+a)B + c)`) -> policy head (linear, 7 logits) and value head (dense 32 relu -> tanh). Loss = value MSE + policy cross-entropy + L2 on weight matrices (not biases), manual backward, Adam.
- `mcts.py` PUCT search, Dirichlet root noise (legal moves only), temperature, self-play generator with the left-right mirror augmentation (Connect-4's only symmetry, so 2-fold rather than 8-fold).
- `players.py` baselines (random, plain UCT with 100 random rollouts, negamax alpha-beta depth 4 with a centre-weighted heuristic), match play, Bradley-Terry Elo fit.
- `run_experiments.py` the training loop, ablations, wandb; `figures.py`; tests.

Choices and deviations from the paper, all deliberate:
- Adam lr 1e-3 instead of SGD with momentum and a stepped lr (less tuning on a tiny net).
- Dirichlet alpha = 1.0, eps 0.25 (paper rule: alpha ~ 10 / typical legal moves; Connect-4 has about 7, so about 1.4, I rounded down to 1.0). c_puct 1.5.
- Moves: tau = 1 for the first 10 plies (the policy target is always the tau = 1 visit distribution), greedy after that. Evaluation is greedy with no noise.
- `sqrt(max(sum N, 1))` in the PUCT term so the very first simulation at a node already follows the prior (with plain `sqrt(0)` every edge ties and the first legal column wins).
- Q of an unvisited edge is 0 (AlphaGo Zero convention).
- No second symmetry trick inside MCTS (AlphaGo Zero averaged the net over random symmetries during search), and no tree reuse between moves.
- Illegal moves are masked in the prior and renormalised, as in the paper's Table S2 note; the training loss uses the full 7-way softmax.
- The paper's "best player" gating from AlphaGo Zero is dropped, as in AlphaZero: self-play always uses the latest net.

## Entry 2 - Verification before any training (2026-12-24)

Logs: `logs/tests.log`, `logs/rules_check.json`, `logs/gradcheck.json`; figure `figures/gradcheck_summary.png`. Run with `python run_tests.py` (no pytest needed).

Rules (`test_connect4.py`) against an independent naive 2D-array implementation that scans every cell and direction:
- perft(0..6) on 6x7 = 1, 7, 49, 343, 2401, 16807, 117649 (= 7^d, no win is possible before ply 7). perft(7) = 823536 = 7^7 - 7: the 7 missing sequences are the ones that stack 7 stones in one column, which overflows 6 rows. Matches the hand count.
- perft equal to the naive implementation on 4x4 depth 8 (57756), 4x5 depth 7 (76300), 5x4 depth 7 (16296), where wins and full columns occur.
- 3000 random playouts on 6x7 (63667 plies): identical terminal value and identical legal-move list at every ply.
- Exact negamax solver on small boards agrees with a naive-board solver: 4x4, 3x5, 5x3 all value 0 (draw).
- planes and mirror round trip.
I did not use a published 6x7 solver value (first player wins) because solving 6x7 in Python is out of reach; the small-board solver agreement and perft equality are the rule checks.

MCTS (`test_mcts.py`):
- Backup signs: a chain root -> mid -> leaf with leaf value +0.7 for the mover at the leaf must store -0.7 on the edge into the leaf and +0.7 two plies up, and a leaf value -1 must give the parent +1.
- Forced win: with three in a column and uniform priors and a zero-value evaluator, 200 simulations pick the winning column and its Q at the root is above 0.95 (the +1 comes only from the terminal state, so a flipped sign anywhere breaks it).
- Forced block: O to move against three in a column picks the block; every non-blocking edge has negative Q below the block's Q (sign through two plies).
- Dirichlet noise changes the priors, sums to 1, never touches illegal moves (a full column keeps prior 0 and visit count 0); visit policy at tau = 1 is `N / sum N`, tau = 0 is one-hot.

Gradcheck (`test_gradcheck.py`, float64, loss = value MSE + policy CE + L2 with c = 1e-3 so a wrong L2 gradient would show, batch 16, 16 tensors, 4 random entries each, best of eps 1e-4/1e-5/1e-6 per tensor because relu kinks make one eps fail): max relative error 8.2e-8 (W0), 3.9e-8 (B1), 4.3e-8 (Wv2), everything else below 1e-8. Policy head only (Wp, bp) 1.5e-9, value head only (Wv1, bv1, Wv2, bv2) 5.3e-9.
eps sweep (max relative error over tensors, 3 entries each): the correct backward has the usual U shape: 1e0 at eps 1e-1, a floor of 1.5e-7 at eps 1e-4, rising again to 3e-1 at eps 1e-10 where float64 rounding dominates (`figures/gradcheck_summary.png`).
Negative controls, two deliberately broken backward passes: dropping the residual skip gradient (`no_skip_grad`) and dropping the tanh derivative (`no_tanh_grad`). Both sit at relative error 1.0 for every eps from 1e-1 to 1e-10, i.e. they do not improve as eps shrinks, which is what a real bug looks like and what noise does not. Gradcheck asserts max error > 1e-3 for both controls, so it cannot pass on a wrong backward.
One note: numpy 2.1 with macOS Accelerate prints spurious divide / overflow / invalid RuntimeWarnings on finite matmuls (all outputs and gradients are finite, checked). `nn.py` filters only that message, nothing else.

## Entry 3 - Local training run (2026-12-24, one seed, small budget)

Command: `python run_experiments.py --tag local --iters 10 --games 16 --steps 100 --eval-games 8 --jobs 4` (wandb offline, group 37_alphazero, 29 logged keys per iteration including 3 histograms). Per iteration: 16 self-play games, 100 Adam steps of batch 128 from a replay buffer (cap 30000 positions, mirror augmented), then 8 greedy games vs each of random, UCT-100-rollouts, minimax-4, plus the raw net (no search) vs random. 160 self-play games per run in total. Wall time 6.8 min with 4 jobs in parallel on a Mac at load average ~35, per-config times 2.0 / 3.7 / 6.5 / 3.1 min.
Files: `logs/local_*.json` (every metric every iteration), `logs/local_run.log`, `logs/local_summary.md`, `figures/local_winrate_elo.png`, `local_losses.png`, `local_ablations.png`.

Anchors (20 games each, `logs/local_anchors.json`): UCT-100 rollouts beats random 18-0-2 (W-D-L), minimax-4 beats random 20-0-0 and beats UCT 20-0-0. So the Elo ladder is random < UCT < minimax-4.

Mean of the last 3 evaluations (8 games each, so +-0.15 noise per point; Elo from a Bradley-Terry fit with random = 0):

| config | vs random | vs UCT-100 | vs minimax-4 | Elo |
|---|---|---|---|---|
| sims25 | 0.92 | 0.62 | 0.12 | 409 |
| sims50 | 0.96 | 0.96 | 0.12 | 585 |
| sims100 | 0.96 | 0.88 | 0.35 | 598 |
| sims50, no Dirichlet noise | 0.96 | 0.92 | 0.00 | 529 |

Reading it honestly:
- Training signal is real: policy cross-entropy falls from 1.93-1.95 (uniform is ln 7 = 1.946) to 1.49-1.64, net policy entropy from 1.94 to 1.51-1.64, value MSE from about 0.3-0.4 to 0.24-0.38. The net alone (no search) beats random 0.71-0.92 of the games.
- Ordering by simulations is monotone in the way the paper would predict (25 < 50 < 100 vs UCT and vs minimax-4, Elo 409 < 585 < 598), but with one seed and 8-game evaluations the difference between 50 and 100 sims is inside the noise, and the curves in the figure jump by +-0.4 between iterations. The honest statement: 25 sims is clearly weaker vs UCT; 50 vs 100 is undecided.
- Noise ablation: no-noise is not better, and it never scored against minimax-4 (0.00 mean of the last 3), but 1 seed at 8 games cannot distinguish 0.00 from 0.12. Self-play P1 win fraction was 0.75-0.88 with no noise vs 0.38-0.62 with noise, a bigger and more believable gap (my guess, untested: less opening variety without noise), but it is still 3 iterations of 16 games.
- The AZ player never gets clearly past minimax-4 in this budget (best 0.35 score, sims100). 160 games is tiny; the paper used tens of millions. I make no claim that this setup reaches strong play.
- Elo is noisy for the same reason (a single 8-game point moves the fit by hundreds of points). The queue run uses 16 eval games every 2 iterations, 2 seeds, 20 iterations to tighten it.

## Entry 4 - Kaggle run (queued, not launched)

`tools/kaggle/queue/37_alphazero/` has the notebook, `kernel-metadata.json` (id srijan1upadhyay/pfs37-alphazero-cpu) and `QUEUE_NOTES.md`. Plan: all 4 configs x 2 seeds (100, 101), 20 iterations of 20 games, 120 steps, 16 eval games every 2 iterations, 30-game anchors, 4 processes, 45 min cap per job, 110 min deadline checked inside self-play search, train loop and eval matches. Results go here as Entry 5 when pulled.

## Bugs found and fixed on the way
- Terminal tree nodes were built with `len(None)`; fixed by giving terminal nodes empty edge arrays (caught by the forced-win test on the first run).
- First draft of the "block" test asserted Q(block) > -0.5 against a stale hand estimate; with a zero-value evaluator non-blocking edges settle at -0.5, so the real check is the ordering `Q(other) < 0` and `< Q(block)`.
- Naive-reference tests were too slow (full 6x7 perft(7) on the list board, 4x5 / 5x4 solver): shrunk to deeper perft on small boards plus 3000 random 6x7 playouts, and solver boards 4x4 / 3x5 / 5x3. Bitboard perft(7) on 6x7 still runs in 2 s.


## Entry 6 - Kaggle run (2026-12-24)

Kaggle CPU `pfs37-alphazero-cpu`, 11.6 min total (the grid itself 10.4 min). Connect-4 6x7, 2 seeds (100, 101), 20 self-play iterations each (20 games per iteration), MCTS simulations per move 25 / 50 / 100, plus a 50-sim run without Dirichlet root noise. Raw per-run json, per-iteration metrics, summary and the run log in `logs_kaggle/`; figures `figures_kaggle/kaggle_*.png` (win rate and Elo, losses, ablations).

**Deviation first: this is a very small budget.** 20 iterations of 20 games each (about 400 self-play games per seed) is a toy scale, an order of magnitude beyond smoke and far below anything the paper reports. The Kaggle wandb sync failed (no key), so nothing is on wandb.

| config | seeds | iters | vs random | vs 100-rollout UCT | vs depth-4 minimax | Elo | minutes |
|---|---|---|---|---|---|---|---|
| 25 sims | 2 | 20 | 0.97 | 0.81 | 0.12 | 585 | 2.3 |
| 50 sims | 2 | 20 | 1.00 | 0.83 | 0.19 | 648 | 4.1 |
| 100 sims | 2 | 20 | 0.99 | 0.94 | 0.23 | 736 | 7.1 |
| 50 sims, no root noise | 2 | 20 | 0.99 | 0.53 | 0.18 | 493 | 3.1 |

(Elo is a Bradley-Terry fit over all matches in the run, anchored to the baselines; it is relative within this run, not a calibrated rating.)

What it says:
- More MCTS simulations per move gave a higher score against the UCT rollout baseline and a higher Elo (25: 0.81 / 585, 50: 0.83 / 648, 100: 0.94 / 736), consistent in direction with the paper. Two seeds and no intervals; the 25 vs 50 gap is small.
- **No config beats the depth-4 alpha-beta baseline**: best is 0.23 (100 sims). The agent learns to beat random and rollout play but is not yet competitive with a simple search, so "self-play learns Connect-4" is only partly shown.
- Removing Dirichlet root noise cut the score against rollout UCT from 0.83 to 0.53 (493 vs 648 Elo), so exploration noise helped here, at 2 seeds. This is the largest effect in the table.
- The per-iteration eval is on few games (win rates move in steps of 0.03-0.06 between iterations in the logs), so single-iteration curves are noisy; compare final rows, not curve wiggles.
