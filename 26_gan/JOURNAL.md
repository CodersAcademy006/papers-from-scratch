# 26 — Generative Adversarial Nets

Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair, Courville, Bengio. NIPS 2014.
arXiv:[1406.2661](https://arxiv.org/abs/1406.2661) (v1, 10 Jun 2014). Issue: #21.

---

## Entry 1 — Sourcing and first read

PDF is local only (`paper.pdf`, gitignored), read with `pdftotext`. Read in full: Sections 1-6 and
Tables 1-2. Equations transcribed, as implemented:

- Value function (Eq. 1): `min_G max_D V = E_x[log D(x)] + E_z[log(1 - D(G(z)))]`.
- Optimal D (Eq. 2): `D*(x) = p_data / (p_data + p_g)`. At the optimum `C(G) = -log 4 + 2 JSD(p_data || p_g)`
  (Eq. 6), so a perfectly trained D settles at 1/2 and the two-player loss at `2 ln 2 = 1.386`. I draw that
  line on the loss plot as the reference.
- Algorithm 1: for each iteration, k steps of D ascending `1/m sum [log D(x) + log(1 - D(G(z)))]`, then one G
  step descending `1/m sum log(1 - D(G(z)))`. Paper used k = 1, momentum.
- Sec. 3: early on `log(1 - D(G(z)))` saturates, so train G to maximise `log D(G(z))` instead; same fixed point,
  stronger gradient. Implemented as `--loss nonsat` (default) and `--loss minimax` (Algorithm 1 literal).
- Sec. 5: G = mix of ReLU and sigmoid, D = maxout with dropout, noise only at G's input. Evaluation = Gaussian
  Parzen window on G samples, sigma by cross-validation on a validation set (Table 1: MNIST 225 +- 2).

**What the paper does not say** (gaps I had to fill, none of these are transcribed facts): layer widths, number
of maxout pieces, learning rate, momentum value, dropout rates, init, batch size, number of epochs, the
validation split, and the Parzen sigma grid. The paper points at code on GitHub that I did not consult. My
choices: z in R^100 uniform(-1,1); G 100-1200-1200-784 ReLU/ReLU/sigmoid; D 784-(maxout 240 x 5 pieces)x2-1 with
input dropout keep 0.8 and hidden keep 0.5; batch 100; SGD with momentum ramped 0.5 to 0.7. This matches the
shape of what is commonly reported for the MNIST net but is not verified against the authors' config.

## Entry 2 — Design

- Files: `layers.py` (Linear, Maxout, ReLU, Sigmoid, Dropout, Sequential, hand backward), `gan.py` (G/D builders,
  both losses and their gradients, SGD+momentum), `metrics.py` (Parzen, NN distance, diversity, own classifier),
  `train.py`, `figures.py`, `test_gradcheck.py`, `lr_probe.py`, `parzen_baselines.py`.
- Maxout from scratch: one matmul to `units*k` pieces, reshape, max over the piece axis; backward scatters the
  gradient to the argmax piece only.
- D outputs a logit; the sigmoid is folded into the loss (`softplus`) so `log D` never underflows. Both G losses are
  functions of D's logit and have closed-form gradients (derivations are in the `gan.py` docstring).
- One D forward on `[real; fake]` concatenated (dropout masks are per-row so this equals two forwards).
- G step: z -> G -> D (dropout still on, as in training D) -> loss; backward through D into G. D's gradients from
  that pass are scratch and thrown away; only G is updated.
- Data: 50k train for G/D, last 10k of the 60k train set as the validation set for sigma, 10k test.
- Alternatives I did not take: Adam (paper says momentum; keeping the paper's optimiser keeps the experiment
  about the paper), batch-norm (does not exist in 2014).

## Entry 3 — Gradchecks

`test_gradcheck.py`: small float64 nets, central differences, dropout masks frozen so the +/- evaluations are the
same function. Checks D-loss wrt every D parameter tensor, and G-loss (both variants) wrt every G parameter tensor
with the gradient flowing through D. Median relative error per tensor is below 1e-6 and max below 1e-4 for all 18
tensors (see `logs/gradcheck.log`).

![gradcheck](figures/gradcheck_summary.png)

**Failure, harness bug (real, caught by the check itself):** first run asserted on `G loss[minimax] 4.Linear.b`
with max rel. error 1.2e-4. Root cause: my `check()` read each tensor's analytic gradient lazily, but evaluating
the loss function for the finite difference re-runs backward and overwrites the stored gradients, so later
tensors were compared against gradients left over from a perturbed point. Fix: snapshot all analytic gradients
before any perturbation. After the fix every tensor passes with a wide margin.

## Entry 4 — First training attempt diverged; stability probe

Smoke run (2 epochs x 30 iters, real MNIST, all code paths including wandb and the final evaluation, lr 0.1 for
both nets as in the original-style setup): second epoch showed `lossD 3.8e24`, `gnD 1e19`. The smoke
pipeline itself worked end to end; the training setup did not.

`lr_probe.py` (400 iterations, real MNIST, same net, lr varied, no evaluation; this ran locally before the
machine was declared too tight for local sweeps):

| lr | iterations before stop | final D loss | max D grad norm |
|---|---|---|---|
| 0.1 | 67 (diverged, stopped at loss > 1e4) | 1.5e4 | 5.2e3 |
| 0.05 | 285 (60 s wall limit) | 0.003 (D has won) | 29 |
| 0.02 | 359 | 0.19 | 35 |
| 0.01 | 354 | 0.84 | 33 |
| 0.005 | 272 | 0.75 | 27 |

![lr probe](figures/lr_probe.png)

Reading: lr 0.1 with my He-style init blows up (the original setup probably relied on a small init and/or a
max-norm constraint on the maxout weights, which the paper text does not mention; I did not add one). At 0.05
and 0.02 D drives its loss toward 0, the regime in which the minimax G loss saturates. So the full runs use
lr 0.01 (plus one run at 0.02 with decay for contrast). I also added a divergence guard to `train.py` (stop
when D loss > 1e4) because the original non-finite-only check let a loss of 1e24 through.

## Entry 5 — Where full runs go

The coordinator told me the Mac is short on RAM/disk, so full runs go to Kaggle CPU (account srijan1upadhyay): dataset
`gan26-src` holds the six source files; four script kernels (a: non-saturating lr .01 k=1; b: saturating
`minimax` lr .01 k=1; c: non-saturating k=2; d: non-saturating lr .02 with 0.97 per-epoch decay). Each kernel runs
a real-data smoke stage (2 epochs x 20 iters, with eval and final eval) and asserts it passed before the 60-epoch
run, which has its own 200-minute deadline. wandb runs in offline mode on Kaggle (the account's server is a custom
host that the kernel does not know); the offline runs are synced from the downloaded output afterwards.

## Entry 6 — Parzen metric: how much to trust it

`parzen_baselines.py`: same protocol as the paper (2000 samples, sigma by validation CV, 2000 test points), but the
"generators" are not models:

| sample set | Parzen test log-lik (nats) |
|---|---|
| real train images (a memoriser) | 144.6 +- 4.7 |
| real train, shifted 3 px | -85.2 +- 2.2 |
| real train, 3x3 blurred | **236.2 +- 3.3** |
| mean image + noise | -211.3 +- 1.2 |
| pixel-shuffled real | -282.8 +- 2.3 |
| uniform noise | -619.6 +- 0.2 |

![baselines](figures/parzen_baselines.png)

A blurred copy of the training images scores 90 nats higher than the training images themselves, and its number
is above the paper's 225 reported for adversarial nets on a (same-protocol, larger-n) estimate. So the Parzen
number rewards smooth, mean-like samples and is not a quality or likelihood measure; that confirms the paper's own
caveat ("somewhat high variance and does not perform well in high dimensional spaces"). Note also that the
estimate depends on the number of samples: the paper's setup is not fully specified, so my absolute numbers are
not directly comparable to Table 1.


## Entry 7 — Full runs (Kaggle CPU, 60 epochs, 30,000 iterations each, real MNIST)

All four kernels finished (status COMPLETE, no divergence guard hit, no deadline hit). Final eval = Parzen on
10,000 samples with sigma by validation CV, plus nearest-train-image ratio (`nn_ratio`: mean distance of a sample to
its nearest train image divided by the same for a test image, ~1 is real-like) and my own numpy classifier on the
samples. Numbers are from `logs/final_<tag>.json`.

| run | loss, lr, k | D loss (last ep) | D(G(z)) last ep | Parzen test (nats) | nn_ratio | classes hit | class entropy (final) |
|---|---|---|---|---|---|---|---|
| a | nonsat, 0.01, k=1 | 0.001 | 0.00 | -390.0 +- 0.6 | 1.61 | 1 (99.95% one class) | 0.002 |
| b | minimax, 0.01, k=1 | ~0 | ~0 | -458.3 +- 0.3 | 2.50 | 1 | 0.0 |
| c | nonsat, 0.01, k=2 | 0.673 | 0.21 | **+100.9 +- 1.8** | 0.95 | 10 | 0.82 |
| d | nonsat, 0.02 decay 0.97/ep, k=1 | 0.590 | 0.18 | +14.4 +- 1.6 | 1.20 | 9 | 0.92 |

(For reference, the paper's Table 1 reports 225 +- 2 on MNIST; see Entry 6 for why the Parzen number is not
comparable.) Reference line for the D loss is 2 ln 2 = 1.386; no run reached it. Closest was c, whose D loss was
still rising (0.27 at epoch 1, 0.67 at epoch 60) when the run ended, with D(G(z)) rising from 0.02 toward 0.2.

Figures per run: `figures/curves_<tag>.png`, `eval_<tag>.png`, `sheet_<tag>.png`, `nn_<tag>.png`, and per-epoch
samples in `figures/samples_<tag>/`. Live wandb: project papers-from-scratch, group 26_gan.

![sheet a](figures/sheet_gan26-a-nonsat-lr01.png)
![sheet b](figures/sheet_gan26-b-minimax-lr01.png)
![sheet c](figures/sheet_gan26-c-nonsat-k2.png)
![sheet d](figures/sheet_gan26-d-nonsat-lr02.png)

What each run shows:

- **a (the paper's setup as I chose it, k=1)**: collapse. Every fixed z produces the same image (sheet: ten identical
  columns at every epoch; the digit drifts 3/1 -> 0 -> 8), D wins (D(x) 1.0, D(G(z)) 0.0, D loss 0.001, G loss 15).
  The classifier calls 99.95% of samples one class. Epoch-wise class entropy flickers between 1 and 4 classes
  (epoch 43: 4) so the mode drifts, it does not cover the data.
- **b (Algorithm 1 literal, saturating G loss)**: G never learns. D reaches 100% accuracy within 2 epochs, G loss is
  ~0 and its gradient norm is ~1e-2 and falling; samples stay grey noise with a faint blob (sheet b). This is
  exactly the saturation the paper warns about in Sec. 3, measured. The Parzen score of -458 is the worst of the four.
- **c (k=2 D steps)**: the only run that learns the data distribution. The first 20 epochs look like a, then at
  epochs ~20-30 G breaks out of the single-mode phase, class entropy goes 0.0 -> 0.8 and all 10 digits appear by
  epoch 43; Parzen climbs from -333 to +54 at epoch 60 in the in-training 2000-sample estimate (final n=10,000 estimate
  +100.9). Samples are recognisable digits with stroke noise (sheet c, epoch 60). nn_ratio 0.95 means samples sit
  about as close to a train image as a test image does, which the Parzen caveat in Entry 6 says to read as "not
  obviously memorised", not as proof of quality.
- **d (lr 0.02 with decay, k=1)**: also escapes the single-mode phase (epoch 21 -> 31) and ends with 9 classes, but
  samples are blurrier and the Parzen score is lower (+14).

## Entry 8 — Deviations and honest limits

- Net widths, lr, init, dropout, batch size and epoch count are mine, not the paper's (Entry 1); not checked
  against the authors' code. No maxout max-norm. Whether the original k=1 setup would also have collapsed here is
  untested; I only know my version of it did.
- Absolute Parzen numbers are not comparable to Table 1 (sample count, sigma grid and split differ), and Entry 6
  shows the metric ranks blurred real images above real ones. I rely on the class histogram, nn ratio and the
  sample sheets as well.
- One run per configuration, no repeats: the gap between a/d/c could partly be noise. Not claimed as significant.
- The runs end while still moving (c's Parzen and D(G(z)) were still rising at epoch 60, d's too); 60 epochs
  is not a convergence claim.
- Kaggle run used 60 epochs (30k iterations) to fit CPU time; the paper's iteration count is not given.
- wandb: offline on Kaggle, synced afterwards; the in-kernel smoke runs are also in the project (tiny, 2 epochs).

## Entry 9 — What could be improved

- Repeat a and c with a few seeds; an a-vs-c difference this large should survive, the d result less so.
- Try the unmentioned max-norm on the maxout weights and a smaller init, then re-test lr 0.1 and k=1.
- Longer run for c until the D loss approaches 1.386 or collapses again.
- Add a better sample-quality measure than Parzen (e.g. classifier-based accuracy on a conditional variant)
  if this ever needs to be compared across papers.
