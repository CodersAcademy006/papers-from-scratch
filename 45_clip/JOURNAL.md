# 45 - Learning Transferable Visual Models From Natural Language Supervision (CLIP)

Radford, Kim, Hallacy, Ramesh, Goh, Agarwal, Sastry, Askell, Mishkin, Clark, Krueger, Sutskever, ICML 2021, arXiv 2103.00020. Category J. Issue #40.
Numpy only, hand-written backward. Image tower copied from 49_simclr (`simclr.py`, `layers.py`), text tower built on the attention / FFN / LayerNorm functions of 18_transformer (`transformer18.py`). All three copies are unchanged.
STATUS: code and gradcheck verified, notebook queued. No training result exists yet. Entry 3 is a placeholder until the Kaggle run is pulled.

---

## Entry 1 - Deviations first, then what was built (2026-12-24)

Deviations from the paper (all forced by scale; absolute numbers cannot be compared with the paper):
1. Data is CIFAR-10 (50000 train, 10000 test), not 400M web pairs. The "captions" are generated from the CIFAR labels: a random template out of 16 plus a class name (the CIFAR name with prob 0.5, else one of two synonyms, e.g. plane / jet for airplane). So the text side carries exactly the label information and nothing else. This is real image data with real, but templated, text. It tests the CLIP mechanics (contrastive alignment, prompt templates, zero-shot transfer to new prompts) and not language understanding. Flickr8k / COCO captions were not used: no stable direct download link was verified.
2. False negatives: with 10 classes and batch 128, about 13 images per batch share a class, and their captions are near-equivalent. InfoNCE treats them as negatives. The paper has the same issue but at 400M diversity it is negligible; here it caps the achievable in-batch accuracy far below 1.0 and acts as label-noise on the objective. Not corrected (no masking), to keep the loss as in Fig. 3.
3. Encoder: 4-layer plain conv net (widths 32/64/128/128, BN, global average pool, 128-d) instead of ResNet-50 / ViT. Text: 2-layer post-LN transformer, d 64, 4 heads, ff 128, word-level vocabulary of 62 tokens, sinusoidal positions, causal mask, features read at the EOS token (as the paper), instead of a 12-layer BPE transformer with learned positions and pre-LN.
4. Embedding size 64, linear projections without bias. Image augmentation: random resized crop (area 0.5-1) without flip (the paper uses a random square crop only).
5. Optimiser Adam lr 1e-3, 50 warmup steps, cosine, wd 1e-6, batch 128 (paper: Adam variant with decoupled decay, batch 32768, 32 epochs).
6. Temperature: learned as log-scale, init 1/0.07, clipped at 100, as in the paper. Ablation `fixed_tau` freezes it at 0.07.
7. Planned budget is 700 steps (about 1.8 epochs of CIFAR) per config on one Kaggle CPU kernel. That is short; the result will show direction only.

Pipeline: image -> conv encoder f (h, 128-d) -> W_i -> z_i; caption -> tokens [SOT] w1..wn [EOS] -> causal transformer -> EOS state -> W_t -> z_t. Both l2-normalised, `logits = exp(ls) * cos`, loss = 0.5 * (CE over rows + CE over columns), targets on the diagonal (`clip.clip_loss`).
Backward of the loss by hand: with `Pr` the row softmax and `Pc` the column softmax, `dL/dlogits = 0.5 * ((Pr - I) + (Pc - I)^T) / N`, `dcos = scale * dL`, `dzi = dcos @ ut`, `dzt = dcos^T @ ui`, then through l2 normalisation `(du - u (u.du)) / ||z||`, and `d ls = sum(dL * logits)` (the logits are linear in `exp(ls)`). The transposed term and the log-scale gradient are the two easy-to-miss pieces; both are checked.

Evaluation (all on the 10000 CIFAR-10 test images; labels used only to score):
- Zero-shot, prompt ensemble (paper Sec 3.1.4): class prototype = renormalised mean of the l2-normalised text embeddings of the class prompt over a template set; prediction = argmax cosine. Template protocols: `held_ens` (8 templates never seen in training, class name only), `held_single` (mean accuracy of each held-out template alone), `plain` ("a {}."), `train_ens` (the 16 training templates), `all_names` (held-out templates x all 3 names per class). Words that occur only in held-out templates (good, bright, dark, pixelated, shows, example, my) map to `<unk>`.
- Linear probe on frozen h (the paper's standard comparison): standardised features, multinomial logistic regression, full-batch Adam 300 steps, trained on 50000 labelled train images. BN running stats are re-estimated on clean images before every evaluation.
- Baselines: random-init encoder + same probe (floor for the probe), chance 0.10.
- Ablations: `fixed_tau`, `one_template` (a single training template "a photo of a {}." and no synonyms).

Experiment design is in `run_experiments.py`; wandb offline, project papers-from-scratch, group 45_clip, 29 per-step keys (loss and its two halves, in-batch top-1 both ways, pos/neg cosine, temperature, lr, grad norm total/image/text, param norm, embedding std, step/fwd/bwd/opt/data times, pairs per second, RSS, epoch) plus eval keys, histograms of pos/neg cosine, a confusion table.

## Entry 2 - Gradcheck (float64, real CIFAR-10 images and their captions) (2026-12-24)

`test_gradcheck.py`, log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`. Tiny model (conv 4/6/6 on 16x16 crops, text d 16, 2 heads, 2 layers, embedding 8, batch 6). Each entry takes the best relative error over eps in {1e-4, 1e-5, 1e-6}, with an absolute floor 1e-8 in the denominator.

| check | entries | max rel err |
|---|---|---|
| loss alone, dL/dzi, dL/dzt, plus d/d(log scale) | 70 + 1 | 2.5e-9 |
| full model, 37 parameter tensors (conv W, BN gamma/beta, text embedding, 2x [Wq Wk Wv Wo, LN1 g/b, FFN W1 b1 W2 b2, LN2 g/b], Wt, Wi, log-scale) | 213 | 6.3e-8 (median 4.8e-11) |

Eps sweep (median over 12 entries): conv W goes 7.9e-2 at eps 1e-1 down to 6.3e-11 at 1e-5 and back up to 1.9e-6 at 1e-10; text Wq goes 7.2e-3, 4.5e-10 at 1e-4, 3.7e-5 at 1e-10. That is the V shape of truncation error on the left and float64 rounding on the right.
Negative controls, each caught (median error stays flat and large at every eps, best value in brackets): drop the text->image half of the loss gradient (1.0), drop the 1/||z|| factor of the l2-normalisation Jacobian (0.11), BN backward without batch-mean terms (0.09), attention backward without 1/sqrt(dk) (0.58), EOS pooling gradient sent to position 0 (1.0). Script exits 1 if any control is not caught. Result: ALL PASS.

What went wrong on the way: the first run showed relative error 1.0 for every text tensor. Cause: `f(grad=False)` calls `zero_grad`, which zeroes the gradient buffers in place, and the checker read each tensor's saved gradient lazily after earlier tensors had been perturbed. Fix: snapshot all gradients right after the first backward. The conv gradients were never affected because conv layers overwrite (not accumulate) their gradient. A test that is blind to this would have passed a real bug in the text tower as "all zeros"; the 1.0 result is what made it visible.

## Entry 3 - Results (PLACEHOLDER, to be filled from the Kaggle pull)

Not run. The only real-data execution so far is the smoke (4 steps, batch 64, 1000 pretraining images, 500/500 probe; logs `logs/smoke_*.json`, figures `figures/smoke_*.png`). It proves every code path executes (training, mid eval, final eval with all 5 zero-shot protocols, probe, figures, wandb) and nothing else: after 4 steps zero-shot is 0.084 (chance 0.10) and the probe equals the random-init probe. These numbers say nothing about CLIP learning.
Local training trials were stopped on instruction (shared Mac under heavy load); the real run is the notebook `tools/kaggle/queue/45_clip/pfs45-clip-cpu.ipynb`.
Planned table: zero-shot (5 protocols, top-3) vs linear probe vs random-init probe for base / fixed_tau / one_template, one seed. With one seed no claim about ablation differences below a few points can be made.

## Entry 4 - Kaggle run, results (2026-12-24)

Deviations first. Single seed, 700 steps per config (batch 64, small CIFAR-10 images with their captions, 3 configs plus random-init), about 50 minutes on Kaggle CPU, finished without a deadline cut (`logs_kaggle/`, `figures_kaggle/`). No confidence intervals, so differences under a few points are not established. Entry 3 above is the superseded placeholder.

| config | zero-shot, held-out template ensemble | zero-shot top-3 | linear probe | final tau |
|---|---|---|---|---|
| random init | 0.096 | 0.300 | 0.381 | n/a |
| base (learned temperature) | 0.555 | 0.861 | 0.576 | 0.071 |
| fixed tau | 0.557 | 0.859 | 0.575 | 0.070 |
| one template only | 0.571 | 0.870 | 0.594 | 0.071 |

- Zero-shot works: 0.555 vs 0.096 at chance for a random model, from captions alone, on 10 classes. The probe beats the random-init probe by 19 points, so the image tower learned useful features.
- Learned vs fixed temperature: 0.555 vs 0.557, no difference. The learned tau settled at 0.071, almost the fixed value, so at this scale the temperature ablation shows nothing.
- Single template vs template ensembles: the one-template config scored higher (0.571) than base (0.555). With one seed this gap is within what seed noise could produce, so the paper's claim that prompt ensembling helps is not shown here. Zero-shot with held-out synonyms was lower for one_template (0.545 vs 0.558), the only column where it loses.
- Gradcheck: ALL PASS on the notebook run, same as entry 2.

What is not established: scaling, any ablation difference below a few points, behaviour with 400M captions. This is a CIFAR-10 numpy version with templated captions, not the paper's setup.
