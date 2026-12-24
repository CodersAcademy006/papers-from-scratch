# 44 - Neural Ordinary Differential Equations

Chen, Rubanova, Bettencourt, Duvenaud. NeurIPS 2018. arXiv:[1806.07366](https://arxiv.org/abs/1806.07366). Issue: #39.
Everything is numpy float64, no autodiff. Files: `odeint.py` (field with hand vjp/jvp, Euler/RK4, adjoint, backprop-through-solver),
`model.py` (stem, block modes, head, Adam), `test_gradcheck.py`, `run_experiments.py`, `mnist_data.py`.

## Entry 1 - Sourcing and first read

PDF local only (`paper.pdf`, gitignored), read with `pdftotext`. Sections 1-3 and Table 1 read in full, Algorithm 1 transcribed:

- ODE block: `dz/dt = f(z, t; theta)`, output `z(t1) = z(t0) + int f dt` (Eq. 1-3).
- Adjoint `a(t) = dL/dz(t)`, `da/dt = -a^T df/dz` (Eq. 4). Parameter gradient `dL/dtheta = -int_{t1}^{t0} a^T df/dtheta dt` (Eq. 5).
- Algorithm 1: augmented state `[z, a, dL/dtheta]` starting at `[z(t1), dL/dz(t1), 0]`, dynamics `[f, -a^T df/dz, -a^T df/dtheta]`,
  solved backward from t1 to t0. z is *recomputed* backward, nothing from the forward pass is stored.
- Table 1 (MNIST): 1-layer MLP 1.60% / 0.24M; ResNet 0.41% / 0.60M, memory O(L); RK-Net (backprop through RK) 0.47% / 0.22M, O(L~);
  ODE-Net (adjoint) 0.42% / 0.22M, memory O(1), time O(L~). L~ = number of f evaluations.
- Sec 3 claims I test in fixed-step form: memory O(1) for the adjoint, and backward NFE is comparable to forward NFE.

**What the paper does not say / where I deviate** (all deliberate, none transcribed facts):
- Paper uses an adaptive implicit Adams solver (LSODE) with tolerances; I use **fixed-step Euler and RK4**. Reason: both gradient paths
  can then be hand-derived exactly, and the adjoint-vs-backprop gap becomes a clean function of step size. NFE here is therefore
  fixed by K, the paper's "NFE grows during training" / tolerance trade-off (Fig 3) is not reproduced.
- Paper stem = conv downsampling x2 and 6 conv residual blocks. Mine: fixed 2x2 average pool (784 -> 196), Linear(196,64)+ReLU stem,
  f = `W2 tanh(W1 z + w1t * t + b1) + b2` with D = H = 64, Linear(64,10) head. No conv (numpy speed on a loaded Mac). Time enters as an
  extra input to the hidden layer.
- Expect ~97.7% not 99.5%: a 21k-parameter MLP net with no conv and no augmentation cannot reach the paper's numbers. Do not compare to Table 1 error columns directly.
- ResNet baseline: 6 *untied* blocks with the same f architecture, h = 1, `z <- z + f_k(z)` (the paper's ResNet also has distinct block weights, hence 0.60M vs 0.22M).

## Entry 2 - Design

- **vjp / jvp** (`Field`): `h = tanh(W1 z + w1t t + b1)`. `a^T df/dz = ((a W2) * (1 - h^2)) W1`; parameter parts are outer products of the
  same `dpre = (a W2)(1 - h^2)`: `dW1 = dpre^T z`, `dw1t = t * sum dpre`, `db1 = sum dpre`, `dW2 = a^T h`, `db2 = sum a`. jvp is the forward-mode dual.
  Checked by `<a, Jv> = <J^T a, v>` to 1e-16.
- **Adjoint**: the reverse-time ODE is integrated with the *same* solver and the same K as the forward pass (negative step), so the
  only difference from backprop-through-solver is discretisation error. `sign` and `reverse_time` flags exist only to build negative controls.
- **Backprop through solver**: hand-derived reverse of the unrolled loop. Euler: `a <- a + h J^T a`. RK4: stage cotangents
  `gk1 = h/6 a, gk2 = gk3 = h/3 a, gk4 = h/6 a`, then pull back stage by stage (`y4 = z + h k3`, `y3 = z + h/2 k2`, `y2 = z + h/2 k1`), stores z at every step.
- **Memory** is reported two ways: floats the block keeps between forward and backward (`mem/stored_floats`), and peak tracemalloc
  allocation for one gradient computation (numpy allocations only, no interpreter overhead).
- **NFE**: forward = f evaluations in one forward pass. Backward = f evaluations + vjp evaluations (a vjp costs about one f). RK4 backprop
  per step: 3 f (stage recompute) + 4 vjp = 7; RK4 adjoint per step: 4 f + 4 vjp = 8; Euler backprop 1 vjp, Euler adjoint 1 f + 1 vjp.

## Entry 3 - Gradchecks (float64, `logs/gradcheck.json`, `figures/gradcheck_summary.png`)

All pass. Highlights (full list in the log):

| check | value |
|---|---|
| vjp (z, theta), jvp (z, theta) vs central diff | 3e-11 to 5e-10 |
| transpose identity `<a,Jv> = <J^T a,v>` | 1e-16 |
| backprop-through-solver vs central diff (Euler, RK4, dtheta and dz0) | 5e-10 |
| adjoint vs exact backprop, RK4 K=128 | 1.8e-10 |
| adjoint vs central diff of the solver, RK4 K=128 | 1.4e-9 |
| adjoint vs backprop slope in h: Euler / RK4 | 0.97 / 3.89 (theory 1 / 4) |
| central-diff eps sweep (RK4 K=32, vs backprop) | U shape, best 8e-11 at eps=1e-5, 8e-3 at 1e-1, 6e-6 at 1e-10 |
| whole model (stem + block + CE head), 4 modes, sampled params | 1e-8 to 2e-7 |

**Negative controls** (adjoint, RK4 K=64, error vs exact backprop): correct 2.9e-9, **sign of `-a^T J` flipped 1.77**, **backward solve evaluated at
un-mirrored time labels 0.14**. Both are caught by 8 to 9 orders of magnitude over the correct implementation. The wrong-time control is the weaker one
(0.14) because the field's time dependence (`w1t * t`) is small; it would be invisible for an autonomous f, which is why f takes t.

Key point learned here: the adjoint gradient does **not** equal the gradient of the discretised solver at finite step size. I first expected
~1e-9 at small K; it is 1.0 at Euler K=1 and 3.6e-2 at RK4 K=1. It converges to it as h -> 0 at the solver's order.

## Entry 4 - Real-data run (local, seeds 0-1, 15 epochs, Adam 2e-3 cosine, batch 128, MNIST 60k/10k)

Raw logs `logs/local_*`, `logs/local_run.log`; figures `figures/local_*.png`; wandb offline (project papers-from-scratch, group 44_neural_ode, ~35 distinct keys incl. histograms and tables).

| model | solver/K | gradient | test acc % (mean +- std, n=2) | params | block params | NFE fwd | bwd f+vjp evals | floats stored per batch of 128 |
|---|---|---|---|---|---|---|---|---|
| ResNet (untied) | euler/6 | backprop | 97.88 +- 0.09 | 63,562 | 50,304 | 6 | 6 | 57,344 |
| RK-Net | rk4/2 | backprop through RK4 | 97.70 +- 0.03 | 21,642 | 8,384 | 8 | 14 | 24,576 |
| ODE-Net | rk4/2 | adjoint | 97.73 +- 0.02 | 21,642 | 8,384 | 8 | 16 | 8,192 |
| RK-Net | euler/6 | backprop through Euler | 97.75 +- 0.09 | 21,642 | 8,384 | 6 | 6 | 57,344 |
| ODE-Net | euler/6 | adjoint | 97.71 +- 0.07 | 21,642 | 8,384 | 6 | 12 | 8,192 |

What this does and does not show:
- Same qualitative ordering as paper Table 1 (ResNet ~ RK-Net ~ ODE-Net in accuracy, ODE-Net with about a third of the params, adjoint with the least stored state).
  ResNet is nominally highest here (+0.15 pts), but with n=2 seeds and std ~0.05-0.09 this is not separable from noise. Kaggle run (5 seeds) is queued to tighten it.
- Stored floats: adjoint keeps `B*D = 8192` regardless of K; backprop keeps `(K+1)*B*D` (24,576 at RK4 K=2, 57,344 at Euler K=6).
- Backward cost: adjoint does more evals than backprop-through-RK4 (16 vs 14) because it recomputes z backward; the paper's "backward NFE ~0.8x forward" (Fig 3c)
  is an adaptive-solver result and is not reproduced with fixed steps. Compute time over 15 epochs (mean of 2 seeds): adjoint 19 s vs backprop 18 s for RK4, 15 s vs 10 s for Euler.
- Test-time step count (`figures/local_accuracy_nfe.png`, middle): RK4-trained nets keep 97.7% down to K=1; Euler-trained nets drop to 95.2-95.7% at K=1 and
  are flat from K=3. So the network trained with Euler K=6 really is a discrete net tied to its step size, while RK4 K=2 is closer to a continuous flow.

## Entry 5 - Adjoint vs backprop as a function of step size, and memory vs depth (`figures/local_agreement_memory.png`)

Trained ODE-Net (RK4 K=2, seed 0), 256 test images, relative error of dL/dtheta:

| K | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| RK4 adjoint vs backprop | 3.9e-1 | 6.5e-2 | 2.6e-3 | 1.6e-4 | 1.3e-5 | 8.8e-7 | 5.8e-8 |
| Euler adjoint vs backprop | 1.1 | 5.8e-1 | 3.3e-1 | 1.8e-1 | 9.9e-2 | 5.2e-2 | 2.7e-2 |

RK4 error falls 16x per halving of h (order 4), Euler only 2x. At the K the nets were trained with (RK4 K=2, Euler K=6) the adjoint gradient is a
**different** vector from the true gradient of the discretised network: 6.5e-2 and about 0.2 relative. Training still works (accuracy above), so this
is a noisy-but-useful descent direction, not a bug, but anyone using the adjoint with few Euler steps should expect it.
Euler is also far worse on trained weights (2.7e-2 at K=64) than on the random-init gradcheck problem (8e-3 at K=128), so the trained dynamics are harder for a first-order solver.

Memory vs depth (RK4, B=128, D=64, tracemalloc peak of one gradient): adjoint 1.58 MB flat from K=2 to K=512; backprop 1.26, 1.39, 1.64, 2.14, 3.14, 5.14, 9.15, 17.2, 33.2 MB
for K = 2 ... 512, i.e. linear in K. This is the paper's O(1) vs O(L~) memory row. Caveat: it is the adjoint's *state* that is O(1); it still pays 1.58 MB of augmented-state temporaries, which is why backprop is cheaper below K~8.

## Entry 6 - Bugs, gotchas, open items

- numpy 2.1 on macOS (Accelerate) prints bogus "divide by zero / overflow / invalid in matmul" warnings on any large finite matmul. Verified `a @ b == einsum` exactly with all-finite output;
  only that message is filtered in `run_experiments.py`. Not seen on Linux.
- First full run logged the live adjoint-vs-backprop diagnostic with a K=512 reference every 100 steps, which made the adjoint configs look 4x slower. Fixed (`with_ref=False` live, and `train_time_s` now sums step compute only); the table above is from the rerun.
- Not done: adaptive solvers, tolerance sweep (paper Fig 3), conv blocks, the continuous normalizing flows and latent ODE of Sec 4-5. This folder covers Sections 2-3.
- Kaggle CPU notebook built at `tools/kaggle/queue/44_neural_ode/` (not launched): 5 seeds x 30 epochs, seeds 100-104. Results to be added as a new entry.

## Entry 5 - Kaggle run (2026-12-24)

Kaggle CPU `pfs44-node-cpu`, real MNIST 60k/10k, 30 epochs, Adam lr 2e-3 cosine, batch 128. Per-run json, summary tables and figures in `logs_kaggle/` and `figures_kaggle/` (`kaggle_accuracy_nfe.png`, `kaggle_agreement_memory.png`).

**Deviation first: seed counts are uneven.** The plan was 5 seeds (100-104) per config. ResNet-6 got 5; every other config got 4 (the deadline dropped the last seed). The wandb sync did not run on Kaggle.

| model | solver/K | gradient | test acc % (mean +- std) | trainable params | ODE-block params | forward NFE | backward evals | floats stored per batch | train s |
|---|---|---|---|---|---|---|---|---|---|
| ResNet (6 blocks) | euler/6 | backprop | 97.85 +- 0.21 (n=5) | 63,562 | 50,304 | 6 | 6 | 57,344 | 196 |
| RK-Net | rk4/2 | backprop | 97.91 +- 0.07 (n=4) | 21,642 | 8,384 | 8 | 14 | 24,576 | 378 |
| ODE-Net | rk4/2 | adjoint | 97.82 +- 0.11 (n=4) | 21,642 | 8,384 | 8 | 16 | 8,192 | 419 |
| RK-Net | euler/6 | backprop | 97.89 +- 0.07 (n=4) | 21,642 | 8,384 | 6 | 6 | 57,344 | 220 |
| ODE-Net | euler/6 | adjoint | 97.76 +- 0.09 (n=4) | 21,642 | 8,384 | 6 | 12 | 8,192 | 320 |

What holds up:
- **The paper's Table 1 pattern appears for parameters and memory:** the ODE models match the 6-block ResNet on accuracy (97.76-97.91 vs 97.85, differences inside one std) with 3x fewer trainable parameters (21.6k vs 63.6k). The adjoint stores 8,192 floats per batch against 24,576-57,344 for backprop, i.e. memory independent of the number of solver steps, at the cost of more function evaluations (backward evals 12-16 vs 6-14) and 1.5-2x the training time.
- All accuracies here (about 97.8-97.9%) are far below the paper's 99.6%: this is a small MLP-style block at 30 epochs on CPU, not the paper's conv model. The comparison between methods is meaningful, the absolute number is not a reproduction.
- Accuracy differences between the five rows are within about one std at n=4-5. Do not rank them.
