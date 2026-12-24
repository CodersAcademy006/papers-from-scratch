# A Neural Algorithm of Artistic Style (Gatys, Ecker, Bethge 2015, arXiv 1508.06576)

Status: code, gradcheck and a tiny real-data smoke run are done and verified on the Mac. The result runs (14 experiments) are in the Kaggle notebook and NOT run yet. Result sections below are marked PENDING and get filled after the notebook output is pulled.

## Entry 1: Deviations from the paper (read first)

1. Pretrained weights are the Keras VGG19 ImageNet weights (`vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5`, public Google storage URL), the Oxford VGG19 weights converted to Keras. The paper used the VGG-Network weights rescaled so that mean activation of each filter over images and positions is 1 ("normalised network"). I did not rescale. Consequence: loss scales are large (raw content loss about 1e9, style about 1e8 at 128 px) and alpha/beta is not numerically comparable to the paper's 1e-3 / 1e-4 values. I sweep beta at fixed alpha=1 and label results by alpha/beta anyway.
2. The HDF5 file is converted once to `.npz` with h5py, then everything (load, forward, backward, optimiser) is numpy. h5py is only the file reader.
3. Image size 224 px square (32 px in gradcheck, 48 px in the smoke run), not the paper's roughly 512 px. CPU budget.
4. Optimiser: own L-BFGS (two-loop recursion, history 20) with Armijo backtracking only, no strong-Wolfe line search. The paper says L-BFGS without more detail. Adam is run as a comparison.
5. Inputs: caffe preprocessing (BGR, mean-subtracted, 0..255 scale). Output is the raw optimised image clipped to 0..255, no box constraint during optimisation.
6. Style Gram matrices come from a style image resized to the same square size as the content image, one crop each (content crop is centred on the tower, style is a centre crop of the painting).
7. Feature taps are post-ReLU conv outputs (conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 for style, conv4_2 for content), w_l = 1/5, avg pooling as the paper recommends. Max pooling is an experiment.
8. White-noise init is N(0, 20) in mean-subtracted space, one seed (0). Every comparison is one seed, one image pair per style. Nothing here estimates seed variance.
9. Layers beyond conv5_1 are not built (never used).

## Entry 2: What was built

`vgg.py`: VGG19 conv1_1..conv5_1 with hand-written backward wrt the input image. Conv is 9 shifted matmuls, backward is the transposed matmuls scattered back, avg/max pool backward, ReLU mask from the cached pre-activation. Weights are frozen so no weight gradients exist.
`nst.py`: image loading from Wikimedia (public domain, URLs in file), Eq. 1 content loss, Eq. 4 style loss with Gram matrices, total loss, L-BFGS, Adam, logging of 21 keys per evaluation (loss parts, 5 per-layer style losses, grad norm, step, line-search tries, image stats, clip fraction, throughput, timings) plus a pixel histogram to wandb every 50 evals.
`test_gradcheck.py`, `run_experiments.py` (smoke / local / full driver, one subprocess per experiment, deadline checked inside the optimiser loop), `figures.py`.

Gradient derivation used for the style layer, with F in R^(M x N) (positions x channels), G = F^T F, E = 1/(4 N^2 M^2) sum (G - A)^2:
dE/dF = F (G - A) / (N^2 M^2) (G - A is symmetric, so the two terms of the product rule are equal). Content: dL/dF = F - P. The ReLU mask is applied by the network backward, because the taps are post-ReLU.

Data: content = Tour Eiffel (Wikimedia Commons, Benh Lieu Song, public domain per Commons metadata), styles = Starry Night (Van Gogh) and The Great Wave (Hokusai), both public domain.

## Entry 3: Gradcheck (done, `logs/gradcheck.log`, `figures/gradcheck_summary.png`)

Setup: float64, real VGG19 weights, 32x32 crops of the real content and style images, image = content crop + N(0,10) noise, 120 random pixels per check, central differences eps 1e-3, median relative error with an absolute floor.

| check | median rel err |
|---|---|
| content only | 1.9e-10 |
| style only | 8.8e-10 |
| total (alpha 1, beta 1e3) | 9.3e-10 |
| style layers one at a time conv1_1 / 2_1 / 3_1 / 4_1 / 5_1 | 6.9e-10 / 1.1e-9 / 4.6e-10 / 8.8e-10 / 1.2e-9 |
| total with max pooling | 1.1e-9 |

float32 against float64: gradient relative difference 2.6e-7 (the real runs use float32).
eps sweep (median rel err) 0.1: 6.5e-4, 1e-2: 1.1e-10, 1e-3: 1.1e-9, 1e-4: 5.5e-9, 1e-5: 7.3e-8, 1e-6: 7.3e-7, 1e-7: 9.2e-6, 1e-8: 9.1e-5. That is the U shape of a correct gradient: truncation error on the left (eps 0.1), float64 cancellation noise on the right (eps 1e-8).
Negative controls, each compared against the numerical gradient of the correct loss: no ReLU mask in backward gives median rel err 0.99, flipped conv kernel gives 1.00, Gram normalisation N*M instead of N^2 M^2 gives 1.00. All three flagged.
Caveat: the worst single pixel in the max-pool check is 3.3e-2 (a tie or kink inside the max / ReLU where central differences are not valid). The median is the pass criterion; the gradcheck only covers a 32 px image, not the 224 px runs, which share the same code but different shapes.
Runtime note: 840 s on the Mac while the machine was at load 30 or more; it is mostly 2 x ~2000 float64 forward passes.

## Entry 4: Real-data smoke (done, `logs/smoke_*.json`, `figures/smoke_*.png`)

48 px, 12 function evaluations, six experiments covering L-BFGS, Adam, max pool, content init, shortened style layer list and a different content layer. All six exit 0, 21 metric keys per row. Total loss falls for every run (for example main_starry 2.29e11 to 1.30e11 in 12 evals). This only proves the code paths run. 12 evaluations is not a result; the smoke figures are not evidence about quality.
A one-off trial at 128 px, 150 evals (not committed, not a controlled run): L-BFGS reached total loss 5.7e9 from 2.0e11 and the output showed the tower outline under Starry Night textures, still noisy.

Note: numpy 2 with the macOS BLAS prints spurious "divide by zero / overflow in matmul" RuntimeWarnings on float32 matmuls although all values are finite. The float32 vs float64 comparison above is the evidence that results are not corrupted. The driver runs jobs with `-W ignore`.

## Entry 5: Results (PENDING, Kaggle notebook `pfs33-neural-style-cpu`)

Planned grid at 224 px, 300 function evaluations, seed 0: main_starry, main_wave, beta 1e2 / 1e4 / 1e5 (paper Fig. 3 analogue), max vs avg pooling, Adam lr 2 and 10 against L-BFGS, content layer conv2_2 vs conv4_2 (paper Fig. 1 content reconstruction claim), content-image init vs noise init, style layers up to conv1_1 / 2_1 / 3_1 / 4_1 / all five (paper Fig. 1 style reconstruction claim).
What the grid can and cannot show: single seed and a single image pair per style, 300 evals may not reach convergence, raw losses across runs with different style layer sets or different pooling are not on a common scale (different networks or different loss definitions), so those comparisons are visual plus within-run curves only. Any quality claim here is a visual judgement on one image; there is no quantitative style-transfer quality metric in this folder.
