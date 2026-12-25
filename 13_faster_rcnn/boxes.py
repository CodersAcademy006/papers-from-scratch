"""Box utilities: anchors, IOU, Eq. 2 parametrisation, NMS, VOC07 11-point AP. All boxes are (x0,y0,x1,y1) in pixels."""
import numpy as np

CLIP_LOG = np.log(1000.0 / 16)  # cap on tw, th before exp (Fast R-CNN reference code uses the same cap)


def iou_matrix(a, b):
    """a (A,4), b (G,4) -> (A,G)"""
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def make_anchors(H, W, stride, scales, ratios):
    """Section 3.1.1: k = len(scales)*len(ratios) anchors at every feature-map position, centred on the
    receptive field centre. ratio = h/w. Order: (y, x, a) flattened, a fastest, a = scale_idx*len(ratios)+ratio_idx."""
    base = []
    for s in scales:
        for r in ratios:
            w, h = s / np.sqrt(r), s * np.sqrt(r)
            base.append([-w / 2, -h / 2, w / 2, h / 2])
    base = np.array(base)
    cy, cx = np.meshgrid((np.arange(H) + 0.5) * stride, (np.arange(W) + 0.5) * stride, indexing="ij")
    ctr = np.stack([cx, cy, cx, cy], -1).reshape(-1, 1, 4)
    return (ctr + base[None]).reshape(-1, 4)


def encode(ref, box):
    """Eq. 2 starred side: (tx,ty,tw,th) of `box` relative to `ref` (anchor or proposal)"""
    wa, ha = ref[:, 2] - ref[:, 0], ref[:, 3] - ref[:, 1]
    xa, ya = ref[:, 0] + wa / 2, ref[:, 1] + ha / 2
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    x, y = box[:, 0] + w / 2, box[:, 1] + h / 2
    return np.stack([(x - xa) / wa, (y - ya) / ha, np.log(w / wa), np.log(h / ha)], -1)


def decode(ref, t):
    """inverse of encode"""
    wa, ha = ref[:, 2] - ref[:, 0], ref[:, 3] - ref[:, 1]
    xa, ya = ref[:, 0] + wa / 2, ref[:, 1] + ha / 2
    x, y = xa + t[:, 0] * wa, ya + t[:, 1] * ha
    w, h = wa * np.exp(np.minimum(t[:, 2], CLIP_LOG)), ha * np.exp(np.minimum(t[:, 3], CLIP_LOG))
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], -1)


def clip_boxes(b, size):
    return np.clip(b, 0, size)


def nms(boxes, scores, thr):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious <= thr]
    return keep


def voc07_ap(recall, precision):
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        p = precision[recall >= t].max() if (recall >= t).any() else 0.0
        ap += p / 11
    return ap


def evaluate_map(all_dets, gt_list, ncls=20, iou_thr=0.5):
    """all_dets: per image list of (x0,y0,x1,y1,score,cls); gt_list: per image (K,6) [x0,y0,x1,y1,cls,difficult]
    (same scale as dets). Same protocol as 12_yolo: VOC07 11-point AP, difficult objects ignored."""
    aps = []
    for c in range(ncls):
        gts = {n: g[g[:, 4] == c] for n, g in enumerate(gt_list)}
        npos = sum(int((g[:, 5] == 0).sum()) for g in gts.values())
        used = {n: np.zeros(len(g), bool) for n, g in gts.items()}
        dl = [(n, d) for n, ds in enumerate(all_dets) for d in ds if d[5] == c]
        dl.sort(key=lambda t: -t[1][4])
        tp = np.zeros(len(dl)); fp = np.zeros(len(dl))
        for k, (n, d) in enumerate(dl):
            g = gts[n]
            if len(g) == 0:
                fp[k] = 1; continue
            ious = iou_matrix(np.array(d[:4])[None], g[:, :4])[0]
            m = int(ious.argmax())
            if ious[m] >= iou_thr:
                if g[m, 5]:
                    continue
                if not used[n][m]:
                    tp[k] = 1; used[n][m] = True
                else:
                    fp[k] = 1
            else:
                fp[k] = 1
        if npos == 0:
            aps.append(float("nan")); continue
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        aps.append(voc07_ap(tp / npos, tp / np.maximum(tp + fp, 1e-12)) if len(dl) else 0.0)
    return float(np.nanmean(aps)), aps
