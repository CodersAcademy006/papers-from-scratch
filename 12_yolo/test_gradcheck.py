"""Gradcheck: (1) Eq.3 loss alone vs prediction, (2) full net through the loss, per tensor.
Pass criterion = median relative error (a worst-case-only criterion false-alarms on ReLU kinks,
see 10_unet JOURNAL). Responsibility and IOU target are frozen during finite differences."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from yolo_net import YOLO
from yolo_utils import encode
from yolo_loss import yolo_loss
from voc_data import build

import sys
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-7
rng = np.random.default_rng(0)
im, bx = build("train", 112)
n = 4
obj, box, cls, _, _ = encode(bx[:n])
x = im[:n].transpose(0, 3, 1, 2).astype(np.float64) / 255 - 0.5


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-8)

# 1) loss alone
pred = rng.normal(0.3, 0.5, (n, 7, 7, 30))
pred[..., [2, 3, 7, 8]] = np.abs(pred[..., [2, 3, 7, 8]])
L, d, parts, fr = yolo_loss(pred, obj, box, cls)
errs = []
for _ in range(300):
    idx = tuple(rng.integers(0, s) for s in pred.shape)
    e = 1e-6
    pred[idx] += e; Lp = yolo_loss(pred, obj, box, cls, fr)[0]
    pred[idx] -= 2 * e; Lm = yolo_loss(pred, obj, box, cls, fr)[0]
    pred[idx] += e
    errs.append(rel((Lp - Lm) / (2 * e), d[idx]))
res = {"loss->pred": errs}
print("loss alone: median %.2e max %.2e (n=%d, loss=%.3f, parts=%s)" % (np.median(errs), max(errs), len(errs), L, {k: round(v, 3) for k, v in parts.items()}))
assert np.median(errs) < 1e-6

# 2) full net
net = YOLO(1)
p = net.forward(x, False)
L, d, _, fr = yolo_loss(p, obj, box, cls)
g = net.backward(d)
for k, P in net.params().items():
    errs = []
    for _ in range(12):
        idx = tuple(rng.integers(0, s) for s in P.shape)
        e = EPS; old = P[idx]
        P[idx] = old + e; Lp = yolo_loss(net.forward(x, False), obj, box, cls, fr)[0]
        P[idx] = old - e; Lm = yolo_loss(net.forward(x, False), obj, box, cls, fr)[0]
        P[idx] = old
        errs.append(rel((Lp - Lm) / (2 * e), g[k][idx]))
    res[k] = errs
    print("%-8s median %.2e max %.2e" % (k, np.median(errs), max(errs)))
    assert np.median(errs) < 1e-4, k

names = list(res)
med = [np.median(res[k]) for k in names]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(names, med, color=["#2a7f62" if m < 1e-4 else "#b3402a" for m in med])
ax.set_xscale("log"); ax.axvline(1e-4, color="#555", ls="--", lw=1); ax.set_xlabel("median relative error (log)")
ax.set_title("12 YOLO gradcheck: loss and every parameter tensor"); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130)
print("PASS")
