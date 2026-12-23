"""Eq. 3 sum-squared multi-part loss, forward + hand-written backward.

Decisions where the paper text is ambiguous (see JOURNAL entry 3):
  * network outputs for w,h ARE sqrt(w), sqrt(h) (final layer linear, so the sqrt term is a plain
    squared error on the raw output, and decoded w = out^2; no NaN from sqrt of a negative).
  * the IOU confidence target is a constant (no gradient through it).
  * 1noobj_ij = complement of 1obj_ij, i.e. every non-responsible box, including the second box
    in a cell that has an object.
  * responsible box = highest IOU with the cell's GT; ties go to box 0.
"""
import numpy as np
from yolo_utils import S, B, C, iou_xyxy, decode_boxes

L_COORD, L_NOOBJ = 5.0, 0.5


def gt_xyxy(obj, box):
    rows, cols = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    cx = (cols[None] + box[..., 0]) / S
    cy = (rows[None] + box[..., 1]) / S
    return np.stack([cx - box[..., 2] / 2, cy - box[..., 3] / 2, cx + box[..., 2] / 2, cy + box[..., 3] / 2], -1)


def yolo_loss(pred, obj, box, cls, frozen=None):
    """pred (N,S,S,30). Returns total loss summed over the batch (NOT averaged), dpred, parts dict, frozen.
    `frozen` = (resp, iou_t) from an earlier call; used by gradcheck so finite differences do not move
    the (non-differentiable) responsibility assignment or the constant IOU target."""
    N = pred.shape[0]
    if frozen is None:
        pb = decode_boxes(pred)                       # N,S,S,B,4
        g = gt_xyxy(obj, box)[:, :, :, None, :]       # N,S,S,1,4
        ious = iou_xyxy(pb, g)                        # N,S,S,B
        best = ious.argmax(-1)
        resp = np.zeros((N, S, S, B), bool)
        np.put_along_axis(resp, best[..., None], True, -1)
        resp &= obj[..., None]
        iou_t = ious
        frozen = (resp, iou_t)
    resp, iou_t = frozen
    noobj = ~resp
    d = np.zeros_like(pred)
    parts = {"xy": 0.0, "wh": 0.0, "conf_obj": 0.0, "conf_noobj": 0.0, "cls": 0.0}
    for j in range(B):
        o = j * 5
        r = resp[..., j]
        for k, name in ((0, "xy"), (1, "xy")):
            e = pred[..., o + k] - box[..., k]
            parts[name] += L_COORD * float((r * e * e).sum())
            d[..., o + k] = 2 * L_COORD * r * e
        for k in (2, 3):
            e = pred[..., o + k] - np.sqrt(box[..., k])
            parts["wh"] += L_COORD * float((r * e * e).sum())
            d[..., o + k] = 2 * L_COORD * r * e
        e = pred[..., o + 4] - iou_t[..., j]
        parts["conf_obj"] += float((r * e * e).sum())
        parts["conf_noobj"] += L_NOOBJ * float((noobj[..., j] * pred[..., o + 4] ** 2).sum())
        d[..., o + 4] = 2 * r * e + 2 * L_NOOBJ * noobj[..., j] * pred[..., o + 4]
    onehot = np.eye(C)[cls]
    e = pred[..., B * 5:] - onehot
    parts["cls"] = float((obj[..., None] * e * e).sum())
    d[..., B * 5:] = 2 * obj[..., None] * e
    return sum(parts.values()), d, parts, frozen
