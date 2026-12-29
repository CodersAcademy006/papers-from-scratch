# 27 DCGAN journal

## 2026-12-25 Kaggle run on real MNIST, plus classifier evaluation and latent interpolation

### Deviations first
- Small model and short run. Kaggle run used `--c 64 --d 32` (G: 100 -> 1024 -> 64x4x4 -> 32x8x8 -> 16x16x16 -> 1x32x32; D: 32/64/128 conv channels), not the paper's wide LSUN/faces nets. 12 epochs, batch 128, Adam lr 2e-4 beta1 0.5, N(0, 0.02) init, uniform z in [-1,1]^100. Wall time 5,348 s on Kaggle CPU (about 440 s per epoch).
- Data: real MNIST train (60,000 images), 28x28 zero-padded to 32x32 and scaled to [-1,1]. The paper trains on LSUN, faces and ImageNet-1k; MNIST is used here because of CPU budget. Nothing here speaks to the paper's bedroom or face results.
- One seed (0), one run. No error bars.
- Parameter file holds weights only, no BN running statistics. The per-epoch sample grids from `train.py` use running stats from training; `eval_gen.py` generates with batch statistics (batches of 250), which is the common DCGAN sampling mode. The two modes give slightly different images; the interpolation and class stats below are from batch-stat mode.
- The classifier is a 784-256-10 MLP trained 3 epochs on real MNIST (test accuracy 0.9718). It is a weak judge: it is only a proxy for digit-likeness and it has never seen the 32x32 pad. This is not FID or Inception Score.
- Kaggle outputs for papers 24 and 27 came back with the kernel slugs swapped (pfs24 slug held the DCGAN output). Assigned by file content.
- The gradcheck in this folder checks every parameter tensor with an `eps/100` repeat on the worst tensor but does NOT have a full eps sweep plot or injected-bug negative controls (house rule asks for them). Not added in this pass. Result below stands as "analytic matches numeric", not as "bug detection proven".

### Gradcheck (float64, central differences, tiny nets; `logs/gradcheck.log`)
All D tensors and all G tensors (through D) pass: median relative error 1e-11 to 4e-8, worst max 1.2e-6 (G ConvT 7). The Kaggle notebook re-ran it before training and also printed ALL GRADCHECKS PASSED (`logs_kaggle/kaggle_stdout.log`). The `eps/100` repeat on the worst tensor gave the same error, so the residual is float64 round-off and not a gradient bug.

### Training (12 epochs, `logs_kaggle/train_kaggle.json`, `figures_kaggle/training_curves_kaggle.png`)
| epoch | D loss | G loss (non-saturating) | D(x) | D(G(z)) | G grad norm |
|---|---|---|---|---|---|
| 1 | 0.238 | 3.885 | 0.934 | 0.077 | 33.6 |
| 4 | 0.484 | 2.512 | 0.838 | 0.162 | 16.7 |
| 8 | 0.553 | 2.199 | 0.799 | 0.200 | 26.9 |
| 12 | 0.463 | 2.502 | 0.832 | 0.169 | 39.5 |

D wins early (D(x) 0.93, D(G(z)) 0.08) and the game settles to D(x) about 0.8, D(G(z)) about 0.2 from epoch 5 on. No divergence, no loss going to zero. Sample grids per epoch: `figures_kaggle/samples_kaggle_ep001..012.png`. Epoch 12 shows recognisable but imperfect digits, some broken strokes.

### Classifier evaluation (`eval_gen.py`, 5,000 generated images, `logs_kaggle/eval_gen_kaggle.json`)
| set | mean confidence | share confidence > 0.9 | class entropy (max 2.303) | mean distance to nearest of 10k real train images |
|---|---|---|---|---|
| generated | 0.859 | 0.607 | 2.283 | 5.48 |
| real test (5,000) | 0.958 | 0.885 | 2.299 | 4.77 |
| uniform noise (1,000) | 0.590 | 0.021 | 0.995 | 15.05 |

Predicted class shares of generated images range from 0.067 (class 5) to 0.131 (class 7); real test ranges 0.088 to 0.117 (`figures_kaggle/class_hist_kaggle.png`).

Reading, with limits:
- All ten digit classes are produced and the class mix is close to uniform (entropy 2.283 of 2.303), so there is no sign of mode collapse at the level of digit class. Within-class diversity is not measured by this test.
- The classifier is less sure about generated digits than real ones (0.86 vs 0.96; 61% vs 88% confident). Generated digits are digit-like but sloppier than real ones, as the sample grids also show.
- Nearest-neighbour distance to real train images (5.5) is slightly above that of real test images (4.8) and far below noise (15.1). Samples are not exact copies of the 10,000 images searched. This is a crude memorisation check against a 10k subset only, not a proof of no memorisation.
- Class counts differ from uniform by up to about 3 points (class 5 low, class 7 high). Class-5 under-representation could be a classifier bias or a generator bias; this test cannot say which.

### Latent interpolation (`figures_kaggle/interpolation_kaggle.png`)
8 random z pairs, 10 linear steps each. Frames change smoothly (a 4/9 turns into a 7, a 5 thickens into a 3 then a 6, a 7 closes into a 9), with no abrupt jumps between neighbouring frames. Predicted class changes along the paths at plausible points (the numbers under each frame). Some mid-path frames are ambiguous blobs. This shows the latent space is continuous at this scale; it does not show disentangled directions (no attribute arithmetic tried).

### Not established
- Seeds, ablations (batchnorm off, other activations, the paper's guidelines one by one), larger models, longer training, FID-like metric. All open.
- Quantitative claim limited to: generator trained 12 epochs on MNIST is stable, covers all classes, and interpolates smoothly, judged by a 97%-accurate MLP.
- wandb ran offline in the notebook and was not synced from this session.
- The eval script ran locally on the Mac in 4 s (one process, 1 BLAS thread, 5,000 samples); smoke outputs are saved with a `_smoke` suffix.

## 2026-12-29 Discriminator features for classification (issue #113)
Protocol and success bar are in the issue, written before any run. `eval_features.py` uses the committed D weights (c=64, d=32; the load asserts every D tensor shape), so no retraining. Kaggle CPU wrapper in `kaggle/`. Only a tiny local smoke has run; no results yet.

## Feature probe results (issue #113)

Trained D 95.82, random D 93.17 / 93.23 / 92.40, raw pixels 87.23 (10 draws, 1000 labels). Bar met: +2.88 over random, +8.59 over pixels, 10/10 wins. First run hit its 90 min deadline; rerun with 300 min, nothing else changed. MNIST only; guideline ablation still missing, grade stays partial.
