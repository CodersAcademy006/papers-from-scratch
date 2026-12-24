"""Target encoding, IOU, NMS, VOC AP for YOLO. Boxes are (x0,y0,x1,y1) normalised to [0,1]."""
import numpy as np

S, B, C = 7, 2, 20


def iou_xyxy(a, b):
    """a (...,4), b (...,4) broadcastable -> (...)"""
    ix = np.maximum(0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
    iy = np.maximum(0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
    inter = ix * iy
    ua = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return inter / np.maximum(ua, 1e-12)


def encode(boxes_list):
    """GT -> grid targets. If two objects share a cell, the larger one is kept (the paper's
    one-object-per-cell limit, Section 2.4). Returns obj (N,S,S), box (N,S,S,4)=[xcell,ycell,w,h],
    cls (N,S,S) int, and the number of GT boxes dropped by cell collisions."""
    N = len(boxes_list)
    obj = np.zeros((N, S, S), bool)
    box = np.zeros((N, S, S, 4))
    cls = np.zeros((N, S, S), int)
    area = np.zeros((N, S, S))
    dropped = 0
    total = 0
    for n, bx in enumerate(boxes_list):
        for x0, y0, x1, y1, c, _ in bx:
            total += 1
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            col, row = min(int(cx * S), S - 1), min(int(cy * S), S - 1)
            if obj[n, row, col]:
                dropped += 1
                if w * h <= area[n, row, col]:
                    continue
            obj[n, row, col] = True
            box[n, row, col] = [cx * S - col, cy * S - row, w, h]
            cls[n, row, col] = int(c)
            area[n, row, col] = w * h
    return obj, box, cls, dropped, total


def decode_boxes(pred):
    """pred (N,S,S,B*5+C) -> boxes (N,S,S,B,4) xyxy normalised. Network w,h outputs are sqrt(w), sqrt(h)."""
    N = pred.shape[0]
    out = np.zeros((N, S, S, B, 4))
    rows, cols = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    for j in range(B):
        p = pred[..., j * 5:j * 5 + 4]
        cx = (cols[None] + p[..., 0]) / S
        cy = (rows[None] + p[..., 1]) / S
        w, h = p[..., 2] ** 2, p[..., 3] ** 2
        out[..., j, :] = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    return out


def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_xyxy(boxes[i][None], boxes[order[1:]])
        order = order[1:][ious <= thr]
    return keep


def detect(pred_one, score_thr=0.01, nms_thr=0.5, use_nms=True):
    """one image pred (S,S,30) -> list of (x0,y0,x1,y1,score,cls). Eq.1: class score = Pr(class|obj) * conf."""
    bx = decode_boxes(pred_one[None])[0]  # S,S,B,4
    dets = []
    for c in range(C):
        sc = np.stack([pred_one[..., j * 5 + 4] * pred_one[..., B * 5 + c] for j in range(B)], -1)  # S,S,B
        b = bx.reshape(-1, 4)
        s = sc.reshape(-1)
        m = s > score_thr
        if not m.any():
            continue
        b, s = b[m], s[m]
        idx = nms(b, s, nms_thr) if use_nms else range(len(s))
        for i in idx:
            dets.append((*b[i], s[i], c))
    return dets


def voc07_ap(recall, precision):
    """11-point AP as in the VOC2007 devkit."""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        p = precision[recall >= t].max() if (recall >= t).any() else 0.0
        ap += p / 11
    return ap


def voc10_ap(recall, precision):
    """area under the monotone precision envelope (VOC2010+ devkit); reported next to the 11-point number."""
    r = np.concatenate([[0.0], recall, [1.0]]); p = np.concatenate([[0.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    i = np.where(r[1:] != r[:-1])[0]
    return float(((r[i + 1] - r[i]) * p[i + 1]).sum())


def evaluate_map(all_dets, gt_list, iou_thr=0.5, ap_fn=None):
    """all_dets: per image list of (x0,y0,x1,y1,score,cls); gt_list: per image (K,6) with difficult flag.
    Returns mAP (over classes with GT) and per-class AP list."""
    aps = []
    for c in range(C):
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
            ious = iou_xyxy(np.array(d[:4])[None], g[:, :4])
            m = int(ious.argmax())
            if ious[m] >= iou_thr:
                if g[m, 5]:
                    continue  # difficult: ignored
                if not used[n][m]:
                    tp[k] = 1; used[n][m] = True
                else:
                    fp[k] = 1
            else:
                fp[k] = 1
        if npos == 0:
            aps.append(float("nan")); continue
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        rec = tp / npos
        prec = tp / np.maximum(tp + fp, 1e-12)
        aps.append((ap_fn or voc07_ap)(rec, prec) if len(dl) else 0.0)
    return float(np.nanmean(aps)), aps
