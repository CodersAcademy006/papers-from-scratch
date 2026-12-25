"""Unit tests for NMS and VOC AP on hand-built cases (empty image, duplicates, difficult flag, two objects)."""
import numpy as np
from yolo_utils import evaluate_map, nms, voc10_ap, voc10_ap


def gt(*rows):
    return np.array(rows, float).reshape(-1, 6)


def D(x0, y0, x1, y1, s, c):
    return (x0, y0, x1, y1, s, c)


def ap3(dets, gts, **k):
    return evaluate_map(dets, gts, **k)[1][3]


g1 = gt([0.1, 0.1, 0.4, 0.4, 3, 0])
assert abs(ap3([[D(.1, .1, .4, .4, .9, 3)]], [g1]) - 1.0) < 1e-9                       # perfect
assert abs(ap3([[]], [g1])) < 1e-9                                                 # no detections
assert abs(ap3([[D(.6, .6, .9, .9, .9, 3)]], [g1])) < 1e-9                         # wrong place
assert abs(ap3([[D(.1, .1, .4, .4, .9, 3), D(.1, .1, .4, .4, .8, 3)]], [g1]) - 1.0) < 1e-9  # duplicate ranks below the TP
assert abs(ap3([[D(.1, .1, .4, .4, .8, 3), D(.1, .1, .4, .4, .9, 3)]], [g1]) - 1.0) < 1e-9  # sorted by score, not input order
assert np.isnan(ap3([[D(.1, .1, .4, .4, .9, 3)]], [gt([.1, .1, .4, .4, 3, 1])]))  # only difficult GT: class skipped
assert np.isnan(ap3([[D(.1, .1, .4, .4, .9, 3)]], [np.zeros((0, 6))]))        # empty image, no GT anywhere
g2 = gt([.1, .1, .4, .4, 3, 0], [.5, .5, .9, .9, 3, 0])
a = ap3([[D(.1, .1, .4, .4, .9, 3)]], [g2]); assert abs(a - 6 / 11) < 1e-9, a  # recall 0.5: thresholds 0..0.5 hit p=1
assert abs(ap3([[D(.1, .1, .4, .4, .9, 3)]], [g2], ap_fn=voc10_ap) - 0.5) < 1e-9
b = np.array([[0, 0, 1, 1], [0.05, 0, 1, 1], [0, 0, .2, .2]], float)
assert nms(b, np.array([.5, .9, .8]), .5) == [1, 2]                           # overlapping lower score dropped
assert nms(b[:1], np.array([.5]), .5) == [0]
print("test_eval OK")
