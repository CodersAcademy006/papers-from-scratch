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

## Entry 4 — Standalone mAP@0.5 evaluation built, not yet run at full size (2026-12-25)

Deviations first:
- Numbering: Entry 3 (Kaggle training run) lives on branch `paper/12-yolo-kaggle` and is not on main yet. This entry is 4 so the two merge without a renumber. Merge that branch first, or expect a trivial JOURNAL.md conflict.
- Evaluation is on the VOC 2007 **val** split (2510 images), not test. Test labels are not in the trainval tarball (entry 2). Numbers are therefore not comparable with the paper's 63.4 mAP, which is VOC07+12 test at 448px with ImageNet pretraining.
- The README line stays unticked until the Kaggle run returns real numbers. Nothing below is a result.
- The checkpoint is embedded in the notebook as float32 (9 MB) to keep the notebook small. On 150 val images float32 and float64 weights gave an identical mAP (0.0174).

What was already there: `train.py` calls `evaluate_map` every 2 epochs, so the 33-epoch run already logged val mAP@0.5 (0.002 to 0.016, best 0.0165 at epoch 30; epoch 32: 0.0090; `logs/train_main.json`). The new work is a standalone script on the final checkpoint with decode variants, so those numbers get an independent re-check and a breakdown.

Built:
- `eval_map.py`: loads a checkpoint, one forward pass over val, then scores the cached predictions under: NMS 0.5 / thr 0.01 (default, 11-point AP), area-under-envelope AP, NMS off, score thr 0.05 and 0.001, NMS 0.3; plus a train subset (500 images) for the val-vs-train gap. Writes `logs/<tag>.json`, `figures/<tag>.png`, logs 36 wandb keys (per-class AP x20, per-variant mAP, throughput, prediction stats). Whole run has a deadline checked inside the forward and decode loops.
- `yolo_utils.py`: `voc10_ap` plus an optional `ap_fn` argument on `evaluate_map` (default unchanged, 11-point).
- `voc_data.py`: `ensure_voc()` downloads and untars the VOC tarball when the JPEGs are missing (needed on Kaggle).
- `test_eval.py`: hand-built cases for AP and NMS: perfect, empty detections, wrong place, duplicate, score ordering, difficult-only class, empty image, half recall (6/11), NMS overlap. All pass.

Checks run on the Mac:
- `test_gradcheck.py` rerun after the edits: PASS, output identical to `logs/gradcheck.log` (median relative error 1e-7 to 1e-6 per tensor).
- Real-data smoke (150 val + 50 train images, all six variants, 8 s): val mAP 0.0174 at default, 0.0146 area AP, 0.0153 without NMS, 0.0244 at thr 0.001, 0.0026 at thr 0.05; train[:50] 0.0122. The 0.05 threshold keeps 1.3 detections per image, so the model's class scores are tiny (max-confidence mean is in `logs/smoke_eval.json`). The numbers are on 150 images, so differences between variants of a few thousandths are noise.
- numpy prints "divide by zero / overflow encountered in matmul" on this Mac, including for a plain `rand @ rand` matmul with finite inputs, and the checkpoint and outputs are all finite. It is a platform warning, not a model problem.

What is NOT established: any real mAP on the full val split, whether NMS helps here (the paper claims 2-3 points; at mAP near 0.01 that is unmeasurable), or anything about the model beyond "it barely detects". Expect the full run to land near the training-time numbers.
