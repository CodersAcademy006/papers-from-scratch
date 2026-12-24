# 12 — You Only Look Once: Unified, Real-Time Object Detection

Redmon, Divvala, Girshick, Farhadi. CVPR 2016.
arXiv:[1506.02640](https://arxiv.org/abs/1506.02640) (v5, 9 May 2016).

Category C (detection) — first paper in the series with a structured, multi-part
regression target instead of a class label.

---

## Entry 1 — Sourcing and first read (2026-12-23)

Fetched the v5 PDF with `curl -sL -f https://arxiv.org/pdf/1506.02640 -o 12_yolo/yolo.pdf`
(gitignored) and read the full text (Sections 1-6, Tables 1-3, Figures 1-6) before
writing any code.

What the paper is: a **loss-function and output-encoding result**. The network is a
plain GoogLeNet-inspired conv stack; the contribution is framing detection as one
regression onto an S x S x (B*5 + C) tensor, plus the multi-part sum-squared loss
that makes that regression trainable.

### Equations transcribed

- Output tensor: S=7, B=2, C=20 -> 7 x 7 x 30. Per box: (x, y, w, h, conf).
  x,y = box centre as offset within its grid cell (0..1); w,h = relative to whole
  image (0..1). One set of C class probabilities per cell, shared by the B boxes.
- Eq. 1 (test time): class score = Pr(Class_i | Object) * Pr(Object) * IOU = Pr(Class_i) * IOU.
- Eq. 2: leaky ReLU, phi(x) = x if x>0 else 0.1x. Final layer linear.
- Eq. 3 (the loss), five sum-squared terms:
  1. lambda_coord * sum_{i,j} 1obj_ij [(x-x^)^2 + (y-y^)^2]
  2. lambda_coord * sum_{i,j} 1obj_ij [(sqrt w - sqrt w^)^2 + (sqrt h - sqrt h^)^2]
  3. sum_{i,j} 1obj_ij (C - C^)^2
  4. lambda_noobj * sum_{i,j} 1noobj_ij (C - C^)^2
  5. sum_i 1obj_i sum_c (p(c) - p^(c))^2
  lambda_coord = 5, lambda_noobj = 0.5. "Responsible" predictor j = the one with highest
  current IOU against the ground truth in that cell. Confidence target C = IOU(pred, truth).
- Training recipe: batch 64, momentum 0.9, decay 5e-4, LR warm-up 1e-3 -> 1e-2, then
  1e-2 (75 ep), 1e-3 (30 ep), 1e-4 (30 ep); dropout 0.5 after first FC; augmentation =
  random scale/translate up to 20%, HSV exposure/saturation up to 1.5x.
- Inference: 98 boxes/image, NMS (paper says it adds 2-3% mAP).

### Things the text leaves ambiguous (to resolve while implementing, logged as found)

- Whether sqrt(w^) is taken of the raw network output (can go negative -> NaN) or of a
  clamped/activated value. Paper says final layer is linear and w,h are "predicted" as sqrt;
  literal reading is ambiguous.
- Whether the IOU confidence target is treated as a constant (stop-gradient) in the
  backward pass. Paper does not say.
- Which predictor is "responsible" when the cell has an object but both boxes are
  untrained (tie-break).
- 24-conv pretraining on ImageNet for a week is not reproducible here.

---

## Entry 2 — Real data measured before any cap is set (2026-12-23)

Source: `https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar`, 460,032,000 bytes
(matches the Content-Length of the official Oxford host), extracted to `data/` (gitignored).
Chosen with the user: VOC 2007 subset, all 20 classes.

Measured on all 5011 trainval annotations (not assumed):
- 15,662 boxes, 3.13 per image on average, max 42 in one image.
- Image sizes: 500x375 (2142), 500x333 (685), 375x500 (393), rest other.
- Class counts are heavily skewed: person 5447, car 1644, chair 1432, bottle 634, ...
- Box area as fraction of image: median 6.4%, 10th percentile 0.52%.

Consequences for scope (to be confirmed by the smoke run, not assumed):
- At a 112x112 input a median box is ~28x28 px, but the bottom decile is ~8x8 px, which a
  7x7 grid at stride 16 will mostly not resolve. Expect low recall on small objects, which
  is also the paper's own stated limitation (Section 2.4).
- Up to 42 objects in one image vs 98 boxes max; multiple objects in one cell collide
  (paper Section 2.4); need to count how many GT boxes are lost to cell collisions at S=7
  and report it as a measured number.

---

## Entry 3 — Kaggle CPU run finished (2026-12-24)

Run `yolo-voc112-train` on the official Kaggle CPU account: 33 epochs, 8.2 h of training, about 2.7 img/s. Raw per-epoch log: `logs/train_main.json`; figure: `figures/kaggle_train_main.png`.

| | epoch 1 | epoch 33 |
|---|---|---|
| total train loss | 7.95 | 5.27 |
| xy | 3.19 | 2.08 |
| wh | 1.83 | 0.53 |
| conf obj | 0.24 | 0.39 |
| conf noobj | 0.146 | 0.071 |
| cls | 2.55 | 2.20 |
| grad norm | 27.5 | 6.9 |

Reading: the loss falls and every part moves the right way, so the training loop and the manual backward are doing real work. I have NOT measured mAP yet. The checkpoint came back with the run output, and an eval pass on the VOC val split is the missing step. Until it exists this entry claims a working training curve only, not a reproduced detector. The model is the 112px reduced variant, not the paper's 448px network, so absolute numbers will be far below the paper's 63.4 mAP.
