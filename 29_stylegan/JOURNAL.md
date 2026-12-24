# 29 StyleGAN (Karras, Laine, Aila 2018, arXiv 1812.04948)

Numpy, hand-written backward, real MNIST. Status 2026-12-24: code and notebook verified, the training grid is NOT run yet (queued for Kaggle). Results below are placeholders to fill after the pull.

## Entry 1 (2026-12-24): setup and deviations FIRST

Deviations from the paper (all deliberate, all shrink the model to numpy size):
- Data: MNIST digits (real, downloaded), zero-padded to 32 and 2x2 average-pooled to 16x16, grayscale, scaled to [-1,1]. Paper: FFHQ / CelebA-HQ 1024x1024. Resolutions here: 4 -> 8 -> 16.
- No progressive growing (the whole 4/8/16 stack is trained from step 0).
- No equalized learning rate. He init instead. The paper's lr multiplier 0.01 on the mapping net is applied as an Adam lr multiplier, set to 0.1 (0.01 would barely move a 2000-step run). Adam beta1=0, beta2=0.99 as in the paper, lr 1e-3.
- Mapping net: 4 FC layers of width 32 (paper 8 x 512), pixel-norm on z, leaky relu 0.2. z and w are 32-d.
- Synthesis channels 32/32/16, 3x3 convs, nearest-neighbour 2x upsample (paper uses bilinear low-pass), 6 style injections (2 per resolution), linear 1x1 toRGB, per-sample AdaIN with eps 1e-5.
- Learned 4x4 const input is initialised randn, not ones. Reason: with ones and noise scale B=0 at init the first instance norm sees zero variance and the 1/sigma backward blows up.
- Noise: single-channel per-pixel gaussian shared across channels, per-channel learned scale B, init 0 (as paper).
- Loss: non-saturating logistic, no R1, no minibatch-stddev layer, no path-length regulariser, no truncation inside training (truncation only at eval, toward an EMA w_avg, decay 0.995).
- Style mixing regularisation: with prob 0.9 per batch a second z, random crossover in 1..5 (one crossover per batch, paper per sample). Variants: `nomap` (w = pixelnorm z, no mapping net, no mixing), `map` (mapping, no mixing), `map_mix` (mapping + mixing 0.9).
- Metrics are NOT the paper's. FID needs Inception. Instead: a small numpy MLP (256-64-10, 95.5% test accuracy on 16x16 MNIST) gives (a) Frechet distance on its 64-d hidden features ("FD"; real-train vs real-test floor 9.24), (b) a perceptual path length (PPL) in the same feature space, eps 1e-2 along a W (or pixel-normed z for `nomap`) lerp with shared noise, (c) class coverage entropy and (d) a style-mixing ownership test: fraction of mixed images whose predicted digit equals source B (the donor of the swapped layers) among pairs whose sources differ. FD values are not comparable to published FID.

Batch 32, 2000 steps per run in the notebook (paper trains for tens of millions of images; this sees 64k).

## Entry 2 (2026-12-24): gradcheck

`test_gradcheck.py`, float64, central differences, median relative error with floor 1e-6, tiny nets (G 1053 params, D 355), noise tensors drawn once and held fixed, including the style-mixing path (crossover 3). All 43 tensors pass: medians 1e-11 to 5e-9, worst single entries up to about 5e-7 (gate: median < 1e-6, max < 1e-4). Log `logs/gradcheck.log`, figure `figures/gradcheck_summary.png`.
- Eps sweep (map.0.W, A.2.W, const): error 0.3 to 0.005 at eps 1e-1..1e-3 (truncation error), about 1e-9 at 1e-5..1e-6, back up to 1e-4..1e-5 at eps 1e-10 (float round-off). A V shape, which is what a correct gradient looks like; a real bug would stay flat. Leaky-relu kinks that flip inside +-eps are handled by retrying at eps/100.
- Negative controls, all caught: (1) AdaIN backward without the mean(dxn*xn) term (worst median 1.35), (2) noise-scale gradient times 0.5 (exactly 0.5 relative error on every B), (3) mixing gradient routed past the crossover (worst median 0.25).
- Weights were lifted by N(0, 0.2) before checking so that noise B (init 0) and the AdaIN paths are live; at paper init several gradients are tiny and the check would be weak.

## Entry 3 (2026-12-24): smoke and the only local training numbers

Smoke (`train.py --smoke`, real MNIST, 6 steps, every path: train, eval, wandb offline, final eval, 4 figures, checkpoint): exit 0 in 6 s after the load dropped. wandb logs 21 train keys (incl. 2 histograms) + 5 eval keys per run, more than the required 15.

One local run was finished before the rule "no local training" arrived: `local100_map_mix` (100 steps, seed 0, 3.2k images). Real numbers, tiny budget: FD 1790 -> 118.6 at step 100 (final eval on 3000 samples: 121.2, FD with truncation psi 0.7: 91.5), PPL 858, class entropy 1.98 of 2.30. Two other runs (nomap, map_mix, 800 steps) were killed by me at step 200+ for machine load: partial evals only, `logs/partial_killed_*.log` (FD 49.9 nomap, 60.2 map_mix at step 200; one seed each, no conclusion).

The same 100-step run gave this mixing-ownership result: swapping coarse layers: predicted class equals A in 67%, equals B in 4%; fine layers: equals B in 47%. That is the opposite of the paper's coarse-controls-identity picture, but the model is 100 steps old and this is one seed. It is not a finding, only a reason to look at the Kaggle result carefully. If it persists after 2000 steps, suspect instance norm in later layers erasing the coarse signal at this size, or a bug in group assignment; gradcheck covers gradient routing, not that the intended layers are swapped, so check `figures/mixing_*.png` by eye.

## Results - Kaggle run (2026-12-24)

Kaggle CPU `pfs29-stylegan-cpu`, the full grid finished in 23.1 min (no deadline cut): 3 variants x 3 seeds x 2000 steps, batch 32, real MNIST at 16x16. Per-run json, histories, training logs and the table in `logs_kaggle/`, figures in `figures_kaggle/` (`ablation_all.png`, per-run samples, mixing, noise, truncation and training curves). wandb sync did not run on Kaggle. **Frechet distance (FD) is computed on features of a small numpy MNIST classifier (test acc 0.955), not Inception, so it is not comparable to published FID.** Floor (real train vs real test, 2000 each): 9.24. Lower is better.

| variant | seeds | FD | FD at truncation 0.7 | class entropy (max 2.303) | style-mix: digit follows B (coarse / middle / fine) |
|---|---|---|---|---|---|
| no mapping network | 3 | 12.3 +- 2.6 | 25.6 | 2.228 | 0.22 / 0.23 / 0.06 |
| mapping network | 3 | 20.3 +- 1.6 | 32.3 | 2.206 | 0.31 / 0.12 / 0.04 |
| mapping + mixing regularisation | 3 | 145.8 +- 146.5 | 156.4 | 1.399 | not computed (one seed collapsed) |

Per-seed FD: nomap 9.5 / 11.7 / 15.7, map 20.3 / 18.3 / 22.2, map_mix 53.2 / 31.6 / **352.7**.

What it says, deviations and failures included:
- **The mapping network did NOT help here.** The plain latent-to-AdaIN model (FD 12.3, close to the 9.24 floor) beats the mapped one (20.3) on all three seeds, which is the opposite of the paper's claim that the mapping network improves quality. At 2000 steps, 16x16 and 4 mapping layers with lr multiplier 0.1 the mapping net is probably just undertrained; I did not test longer training or other multipliers, so this is not evidence that the idea fails at scale.
- **Mixing regularisation is unstable in this setup.** map_mix seed 2 collapsed to a single digit class (class entropy 0.0, FD 352.7, perplexity 8); the other two seeds worked (31.6 and 53.2) but are worse than plain mapping. With 3 seeds I cannot say whether mixing hurts on average or this is one bad initialisation.
- **Style mixing works in the paper's direction for the mapped model:** with coarse layers taken from B the output digit equals B's in 31% of cases (chance about 10%), middle 12%, fine 4%. This resolves the earlier worry from the 100-step local run, where coarse swaps did not move the class (4% vs 47%); at 2000 steps the coarse styles do carry digit identity. Without a mapping network the coarse and middle swaps are about equal (0.22 / 0.23). Numbers come from the aggregate script on 3 seeds; I did not look at every mixing figure by eye.
- **Per-pixel noise has almost no effect.** Noise pixel std is 0.001-0.004 for all runs, i.e. the noise inputs change the output by far less than a pixel level; the stochastic-detail claim is not demonstrated at this scale.
- Truncation (psi 0.7) raises FD in every variant, because it lowers diversity; FD at psi 0.7 should not be read as quality.
- No progressive growing, equalised lr, R1 or minibatch stddev (see deviations at the top).

## Bugs and shortcuts along the way
- Const init ones -> exploding first AdaIN gradient (see deviations), fixed by randn.
- numpy 2.1 on macOS (Accelerate) raises spurious "divide by zero / overflow in matmul" RuntimeWarnings for float32 matmuls with finite results. Suppressed in train.py and the gradcheck, outputs asserted finite.
- Housekeeping slip: I deleted a regenerable, gitignored `wandb/` offline directory with `rm -rf` instead of moving it to Trash. Nothing tracked was lost.
