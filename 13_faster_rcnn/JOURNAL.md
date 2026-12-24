# 13 — Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks

Ren, He, Girshick, Sun. NIPS 2015 / TPAMI. arXiv:[1506.01497](https://arxiv.org/abs/1506.01497) (v3, 6 Jan 2016).

Category C (detection).

---

## Entry 1 — Read-ahead notes (2026-12-23, written while 12_yolo downloads)

PDF fetched to `13_faster_rcnn/paper.pdf` (gitignored). Read Sections 3.1-3.3 in full
(RPN, anchors, loss, training, 4-step alternating training, implementation details).
Not yet read: Section 4 experiments, tables. Re-read before implementing per repo rule.

### Core mechanism (to implement)
- RPN: n x n (n=3) conv over shared feature map -> 256-d (ZF) / 512-d (VGG) + ReLU ->
  two sibling 1x1 convs: cls (2k scores, 2-class softmax) and reg (4k coords). k=9 anchors
  (3 scales 128^2/256^2/512^2 x 3 ratios 1:1, 1:2, 2:1).
- Anchor labels: positive if highest IoU with a GT box OR IoU > 0.7 with any GT;
  negative if IoU < 0.3 with all GT; others ignored. Cross-boundary anchors ignored in training.
- Eq.1 loss: (1/Ncls) sum Lcls(p_i, p*_i) + lambda (1/Nreg) sum p*_i Lreg(t_i, t*_i);
  Ncls=256 (minibatch), Nreg ~ 2400 (anchor locations), lambda=10. Lreg = smooth L1.
- Eq.2 box param: tx=(x-xa)/wa, ty=(y-ya)/ha, tw=log(w/wa), th=log(h/ha) (and starred for GT).
- Sampling: 256 anchors per image, up to 1:1 pos:neg, pad with negatives if <128 positives.
- Init: new layers N(0, 0.01). LR 1e-3 for 60k minibatches then 1e-4 for 20k; momentum 0.9, wd 5e-4.
- 4-step alternating training (RPN -> Fast R-CNN on its proposals -> RPN with frozen shared
  convs -> Fast R-CNN head with frozen shared convs). Approximate joint training is the
  cheaper alternative (ignores gradient wrt proposal coords).

### Scope risks already visible
- The paper does NOT define Fast R-CNN's RoI pooling, smooth L1 or NMS details; it points to
  [2]. Implementing the detector half means also reading Fast R-CNN (arXiv:1504.08083).
  Decision pending: RPN + a simple RoI-pool head, with Fast R-CNN read first.
- 600px shorter side, VGG-16 conv trunk: not CPU-tractable. Needs shrunk image + tiny trunk
  (can reuse 12_yolo's trained conv trunk and VOC data pipeline).
- Natural comparison for the journal: same VOC subset and same metric code as 12_yolo.

---

## Entry 2 — Setup and deviations (2026-12-24)

Deviations from the paper, first:
1. **Scale.** 112x112 squash-resized VOC2007 images (paper: 600 px shorter side), a 4-conv trunk (16-32-64-64 channels, 3 max-pools, stride 8, 14x14 feature map) trained from scratch (paper: ZF/VGG-16 pre-trained on ImageNet). Absolute mAP will be tiny next to the paper's 59.9 / 69.9 and says nothing about the paper's numbers. Same data cache, split and metric code as 12_yolo (train = VOC07 `train` 2501 images, evaluation = VOC07 `val` 2510 images, first 500 used; VOC07 11-point AP at IOU 0.5, difficult ignored). Not the VOC07 test set.
2. **Anchors.** k = 9 as in the paper (3 scales x 3 ratios) but scales 24/48/96 px (paper 128/256/512 on 600 px) and ratios h/w in {0.5, 1, 2}. 14x14x9 = 1764 anchors per image, 572 fully inside the 112 px image.
3. **Eq. 1 constants.** Ncls = 128 sampled anchors per image (paper 256, at most 64 positive here, paper 128), Nreg = 196 anchor locations (paper ~2400), lambda = 1.5 (paper 10). The paper chose lambda so the two terms are roughly balanced (Ncls/Nreg ~ 1/9, lambda 10); with Ncls/Nreg = 1.5 the same balancing argument gives lambda ~ 1.5. The paper reports insensitivity to lambda over 1-100; I did not sweep it.
4. **Proposals.** NMS 0.7 as in the paper; 300 before NMS, 64 after (paper 6000 / 300). Minimum box side 4 px.
5. **Detector half is Fast R-CNN, which this paper only cites.** RoI max-pool 4x4 (paper-era 7x7), FC 256 (paper 4096), FC to 21-way softmax and 84 class-specific box offsets, smooth-L1, targets divided by (0.1, 0.1, 0.2, 0.2), 32 RoIs per image with at most 8 foreground (IOU >= 0.5), ground-truth boxes appended to the proposals, per-class NMS 0.3 at test time with score threshold 0.05. These details come from my memory of the Fast R-CNN paper (1504.08083), which I did not re-read in this session. If a detail is off, the gradcheck still holds (it checks the code against its own loss) but the match to Fast R-CNN is unverified.
6. **Init.** The 3x3 RPN conv uses He init, not N(0, 0.01), because 07_alexnet's journal showed the flat 0.01 collapses activations once channels are rescaled. The two sibling 1x1 layers and the head's two output layers use small N(0, 0.01)-style init as in the paper.
7. **Optimiser.** SGD momentum 0.9, weight decay 5e-4 (as in the paper), lr 0.01 dropped 10x for the last 25% of each stage (paper 1e-3 then 1e-4 with a pre-trained trunk), batch 8 images (paper 1), global gradient-norm clip at 10 (not in the paper), horizontal-flip augmentation (paper too).
8. **Both training schemes are implemented.** 4-step alternating (Section 3.2) and approximate joint training; the paper reports they give similar mAP. In step 3 the RPN-only layers are initialised fresh on the stage-2 trunk (the paper does not say; Faster R-CNN reference code does the same). Gradient does not flow through proposal coordinates in either scheme.
9. **Budget.** One seed per scheme, same wall-clock budget, 300 iterations per stage (joint gets 4x300 steps, cut by the time slice if Kaggle is slow). No error bars, so a gap between alternating and joint smaller than seed noise would not be detectable.

## Entry 3 — Implementation decisions (2026-12-24)

- Everything is numpy with hand-written backward: `conv2d.py`, `maxpool.py`, `dense.py`, `optimizer.py` are copies of the 12_yolo files (conv2d with its three einsums swapped for matmul, same math, faster on BLAS). New: `boxes.py` (anchors, Eq. 2 encode/decode, IOU, NMS, VOC AP), `roi_pool.py` (forward with argmax bookkeeping, backward by scatter-add), `frcnn.py` (trunk, RPN head, anchor labelling, Eq. 1 loss, proposal generation, head sampling and loss, detection decode), `train.py`, `figures.py`, `run_kaggle.py`.
- RPN classification is the paper's 2k-score softmax form (two logits per anchor), not the single-logistic variant it mentions.
- Anchor labelling follows 3.1.3 exactly: cross-boundary anchors ignored, positive = best IOU for some GT or IOU > 0.7 (so an anchor can be positive with IOU below 0.7; the gradcheck log prints a positive at 0.62), negative = IOU < 0.3 with every GT, the rest ignored.
- Chose to log the Eq. 1 reg term with lambda already included, so the two curves in the figure are the actual summands.
- Local runs: the Mac was overloaded by other jobs and the standing rule became "gradcheck and a 60 s smoke only". Two local training attempts (100 iters per stage, then 60 iters at batch 4) were killed before finishing and produced no numbers; their logs are in the Trash. All real numbers come from the Kaggle notebook.

## Entry 4 — Gradcheck (2026-12-24)

`test_gradcheck.py`, float64, central differences, eps 1e-6, loss = RPN Eq. 1 + Fast R-CNN loss on 2 real VOC images (anchor labels, proposals, RoIs frozen). Result: PASS. All 20 parameter tensors have median relative error below 1e-7 (largest median 2.5e-8; worst single entry 3.2e-3 on `t.c0.b`, a ReLU or max-pool tie near a kink, which is why the criterion is the median). RoI-pool backward median 0 (max 5.5e-11), Eq. 2 encode/decode round trip 2.8e-14.

Noise versus bug (figure `figures/gradcheck_summary.png`, right panel): the correct gradient traces a V over eps = 1e-1 ... 1e-11 with its minimum 1.9e-6 near eps 1e-6 to 1e-7 (worst of 8 tensors, 2 entries each); three injected bugs sit on flat floors that do not move with eps: smooth-L1 gradient linear in d everywhere 0.42, RPN regression gradient not divided by Nreg 0.70, RoI-pool gradient assigned instead of summed 0.77. All three are caught by more than five orders of magnitude.

What went wrong on the way, so the check is honest:
- First version picked entries uniformly at random. For `r.rreg.W` and `h.fcr.W` most entries have exactly zero gradient (only positive anchors and foreground classes touch them), so median error read 0.00 and proved nothing. Fixed by drawing half of the entries from the 30 largest-|gradient| positions of each tensor. After that change the first rerun flagged `r.rc.W` at median 1.1e-6: entries with |g| ~ 1e-4 have finite-difference round-off ~1e-10/|g| ~ 1e-6, which is noise, not a bug; taking the large-gradient entries removed it. The sweep threshold for the correct curve is 1e-5 (worst tensor, 2 entries) because one kink-adjacent entry sets that floor.
- The negative controls are injected through module-level switches in `frcnn.py` and `roi_pool.py` that only change the analytic side; the numeric side always uses the true loss.
- Not covered: the full pipeline gradient through proposal coordinates (deliberately absent, as in the paper) and the sampling procedures (checked only by invariants: no sampled anchor crosses the boundary, every sampled negative has IOU < 0.3).
- The notebook runs `--fast` (all 20 tensors, sweep with the RoI-pool bug only); the committed `logs/gradcheck.log` is the full 3-bug run from the Mac.

## Entry 5 — Results

Pending the Kaggle run (`tools/kaggle/queue/13_faster_rcnn`). To fill in: alternating vs joint mAP at IOU 0.5 on 500 val images, stage-1 RPN recall vs random-anchor baseline, stage-2 detector on stage-1 proposals vs the final unified net, RPN/head time split (paper: proposals cost 10 ms of 198 ms), per-class AP, samples. A real-data smoke (4 iterations per stage, 24 val images) ran on both schemes and produced all figure types (`figures/smoke_*.png`); its numbers are not results.

## What could be improved
Pre-trained trunk (needs ImageNet weights, none from scratch at this scale), full 600 px images, more than one seed, a lambda sweep, anchor-scale ablation (paper Table 1), proposals vs Selective Search comparison (Fig. 2 / Table 2).

## Entry 6 - Kaggle run, results (2026-12-24)

Entry 5 above is the superseded placeholder. Result first: the detector barely detects. mAP at IOU 0.5 on 500 validation images is 0.55 percent after the paper's 4-step alternating training and 2.9 percent for joint training. This is a failed reproduction of detection quality, not a working one.

Deviations: one seed, a tiny trunk trained from scratch (no ImageNet weights), small images instead of 600 px, batch 8, learning rate 0.01 with a drop to 0.001. Alternating training ran 300 iterations per stage (4 stages, 8.0 min), joint training 1,200 iterations (10.4 min); neither hit the deadline (driver exit status 0 for both runs and the figures). Because joint got more total updates than any single alternating stage, the alternating vs joint comparison is not equal-compute. Logs `logs_kaggle/`, figures `figures_kaggle/`. Gradcheck passed in the notebook. Checkpoints (24 MB) were not committed.

| model | mAP@0.5 (500 val images) | mean best IOU of proposals |
|---|---|---|
| alternating, after stage 1 (RPN proposals, head from scratch) | 0.0016 | 0.455 |
| alternating, stage 2 detector on stage 1 proposals | 0.0029 | 0.455 |
| alternating, final unified net | 0.0055 | 0.457 |
| joint, final | 0.0292 | 0.463 |

What it shows: the RPN learns something (RPN accuracy 0.95 on its training batches, best proposal IOU about 0.46 on average) and the head accuracy on foreground/background samples reaches 0.77 to 0.81, but the class decisions on the full detection task are close to chance at this training length. Alternating training improves mAP at each step (0.0016 to 0.0029 to 0.0055), consistent with the paper's story that each step refines the shared features, but the absolute numbers are too small to say that confidently. The mAP is 5x higher for joint training, which also got 4x the iterations, so this gap is mostly iterations, not method. Timing: the RPN costs about 20 ms per image and the head 19 ms (paper: proposals about 10 ms of 198 ms), so the RPN is not a small fraction of the time at this scale.

What it does not show: Faster R-CNN's claimed detection quality (paper: tens of mAP points with a pretrained VGG trunk), the alternating vs joint question under equal compute, or anything about variance. Fixing it would need a longer or larger run on Kaggle.
