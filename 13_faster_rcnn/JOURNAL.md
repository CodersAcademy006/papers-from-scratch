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
