"""Scaled-down Faster R-CNN in numpy: shared conv trunk -> RPN (Section 3.1) -> proposals -> RoI pool -> Fast R-CNN head.
Parameter-name prefixes: t. trunk, r. RPN-only layers, h. detector head. Everything has a hand-written backward."""
import numpy as np
from conv2d import Conv2D
from maxpool import MaxPool
from dense import Dense
from roi_pool import RoIPool
from boxes import iou_matrix, make_anchors, encode, decode, clip_boxes, nms

SIZE, STRIDE = 112, 8
SCALES, RATIOS = (24, 48, 96), (0.5, 1.0, 2.0)  # ponytail: paper uses 128/256/512 on 600px images; scaled by ~112/600 and rounded up
K = len(SCALES) * len(RATIOS)
NCLS = 21  # 20 VOC classes + background
STD = np.array([0.1, 0.1, 0.2, 0.2])  # Fast R-CNN target normalisation
BUG = None  # set by test_gradcheck.py to inject a known bug (negative controls)

TRUNK = [("conv", 16), ("pool",), ("conv", 32), ("pool",), ("conv", 64), ("pool",), ("conv", 64)]


def relu(x):
    return np.maximum(0, x)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def sl1(d):
    """smooth L1 value and gradient"""
    ad = np.abs(d)
    return np.where(ad < 1, 0.5 * d * d, ad - 0.5), (d if BUG == "sl1grad" else np.where(ad < 1, d, np.sign(d)))


class Net:
    def __init__(self, seed=0, fc=256, P=4):
        self.P, self.fc = P, fc
        self.trunk, c = [], 3
        for i, sp in enumerate(TRUNK):
            if sp[0] == "conv":
                self.trunk.append(("conv", Conv2D(c, sp[1], 3, 1, 1, seed=seed + i))); c = sp[1]
            else:
                self.trunk.append(("pool", MaxPool(2, 2)))
        self.C = c
        self.rpn_conv = Conv2D(c, c, 3, 1, 1, seed=seed + 50)  # He init (paper: N(0,0.01), which collapses activations at depth, see 07_alexnet journal)
        rng = np.random.default_rng(seed + 51)
        self.rpn_cls = Conv2D(c, 2 * K, 1, seed=seed + 52); self.rpn_cls.W = rng.normal(0, 0.01, self.rpn_cls.W.shape)  # paper: N(0,0.01)
        self.rpn_reg = Conv2D(c, 4 * K, 1, seed=seed + 53); self.rpn_reg.W = rng.normal(0, 0.01, self.rpn_reg.W.shape)
        self.roi = RoIPool(P, STRIDE)
        self.fc1 = Dense(c * P * P, fc, activation=True, seed=seed + 60)
        self.fcc = Dense(fc, NCLS, activation=False, seed=seed + 61); self.fcc.W *= 0.1
        self.fcr = Dense(fc, 4 * NCLS, activation=False, seed=seed + 62); self.fcr.W *= 0.01
        self.anchors = None

    def params(self):
        p = {}
        for i, (k, l) in enumerate(self.trunk):
            if k == "conv":
                p[f"t.c{i}.W"], p[f"t.c{i}.b"] = l.W, l.b
        for n, l in (("rc", self.rpn_conv), ("rcls", self.rpn_cls), ("rreg", self.rpn_reg)):
            p[f"r.{n}.W"], p[f"r.{n}.b"] = l.W, l.b
        for n, l in (("fc1", self.fc1), ("fcc", self.fcc), ("fcr", self.fcr)):
            p[f"h.{n}.W"], p[f"h.{n}.b"] = l.W, l.b
        return p

    # ---- trunk
    def features(self, x):
        self.zs = []
        for k, l in self.trunk:
            if k == "conv":
                z = l.forward(x); self.zs.append(z); x = relu(z)
            else:
                x = l.forward(x)
        return x

    def trunk_backward(self, dx):
        g, zi = {}, len(self.zs)
        for i in range(len(self.trunk) - 1, -1, -1):
            k, l = self.trunk[i]
            if k == "conv":
                zi -= 1
                dx, g[f"t.c{i}.W"], g[f"t.c{i}.b"] = l.backward(dx * (self.zs[zi] > 0))
            else:
                dx = l.backward(dx)
        return g

    # ---- RPN
    def rpn_forward(self, feat):
        N, _, H, W = feat.shape
        self.rH, self.rW = H, W
        if self.anchors is None or len(self.anchors) != H * W * K:
            self.anchors = make_anchors(H, W, STRIDE, SCALES, RATIOS)
        self.rz = self.rpn_conv.forward(feat)
        h = relu(self.rz)
        cls, reg = self.rpn_cls.forward(h), self.rpn_reg.forward(h)
        scores = cls.reshape(N, 2, K, H, W).transpose(0, 3, 4, 2, 1).reshape(N, H * W * K, 2)
        deltas = reg.reshape(N, K, 4, H, W).transpose(0, 3, 4, 1, 2).reshape(N, H * W * K, 4)
        return scores, deltas

    def rpn_backward(self, dscores, ddeltas):
        N, H, W = dscores.shape[0], self.rH, self.rW
        dc = dscores.reshape(N, H, W, K, 2).transpose(0, 4, 3, 1, 2).reshape(N, 2 * K, H, W)
        dr = ddeltas.reshape(N, H, W, K, 4).transpose(0, 3, 4, 1, 2).reshape(N, 4 * K, H, W)
        g = {}
        dh1, g["r.rcls.W"], g["r.rcls.b"] = self.rpn_cls.backward(dc)
        dh2, g["r.rreg.W"], g["r.rreg.b"] = self.rpn_reg.backward(dr)
        dfeat, g["r.rc.W"], g["r.rc.b"] = self.rpn_conv.backward((dh1 + dh2) * (self.rz > 0))
        return g, dfeat

    # ---- detector head
    def head_forward(self, feat, rois):
        """rois (R,5) [img,x0,y0,x1,y1] pixels"""
        pooled = self.roi.forward(feat, rois)
        self.pshape = pooled.shape
        h = self.fc1.forward(pooled.reshape(len(rois), -1))
        return self.fcc.forward(h), self.fcr.forward(h)

    def head_backward(self, dcl, drg):
        g = {}
        dh1, g["h.fcc.W"], g["h.fcc.b"] = self.fcc.backward(dcl)
        dh2, g["h.fcr.W"], g["h.fcr.b"] = self.fcr.backward(drg)
        df, g["h.fc1.W"], g["h.fc1.b"] = self.fc1.backward(dh1 + dh2)
        return g, self.roi.backward(df.reshape(self.pshape))


# ---------------- RPN sampling + loss (Eq. 1)
def rpn_targets(anchors, gt, rng, n_samp=128, max_pos=64, size=SIZE):
    """Section 3.1.3 labelling. gt (G,4). Cross-boundary anchors are ignored. Returns sampled idx, 0/1 labels, positive idx + Eq.2 targets."""
    A = len(anchors)
    inside = (anchors[:, 0] >= 0) & (anchors[:, 1] >= 0) & (anchors[:, 2] <= size) & (anchors[:, 3] <= size)
    lab = -np.ones(A, int)
    am = np.zeros(A, int)
    if len(gt) == 0:
        lab[inside] = 0
    else:
        iou = iou_matrix(anchors, gt); iou[~inside] = -1
        mx, am = iou.max(1), iou.argmax(1)
        lab[inside & (mx < 0.3)] = 0
        gmax = iou.max(0)
        lab[((iou == gmax[None]) & (gmax[None] > 0)).any(1) & inside] = 1  # (i) highest IOU with a GT box
        lab[inside & (mx >= 0.7)] = 1                                       # (ii) IOU > 0.7 with any GT box
    pos = np.flatnonzero(lab == 1); neg = np.flatnonzero(lab == 0)
    if len(pos) > max_pos:
        pos = rng.choice(pos, max_pos, replace=False)
    neg = rng.choice(neg, min(len(neg), n_samp - len(pos)), replace=False)
    idx = np.concatenate([pos, neg]).astype(int); y = np.concatenate([np.ones(len(pos), int), np.zeros(len(neg), int)])
    tgt = encode(anchors[pos], gt[am[pos]]) if len(pos) else np.zeros((0, 4))
    return dict(idx=idx, y=y, pos=pos, tgt=tgt)


def rpn_loss(scores, deltas, tl, nreg, lam):
    """Eq. 1: mean softmax CE over the sampled anchors + lam * sum smooth-L1 over positives / Nreg. Averaged over the batch."""
    N = scores.shape[0]
    dS, dD = np.zeros_like(scores), np.zeros_like(deltas)
    lc = lr = acc = 0.0
    for n, t in enumerate(tl):
        p = softmax(scores[n, t["idx"]])
        lc += -np.log(p[np.arange(len(t["y"])), t["y"]] + 1e-12).mean()
        acc += (p.argmax(1) == t["y"]).mean()
        g = p.copy(); g[np.arange(len(t["y"])), t["y"]] -= 1
        dS[n, t["idx"]] = g / len(t["y"]) / N
        if len(t["pos"]):
            d = deltas[n, t["pos"]] - t["tgt"]
            l, gd = sl1(d)
            lr += lam * l.sum() / nreg
            dD[n, t["pos"]] = lam * gd / (1 if BUG == "nreg" else nreg) / N
    return dict(loss=(lc + lr) / N, cls=lc / N, reg=lr / N, acc=acc / N), dS, dD


# ---------------- proposals
def propose(scores, deltas, anchors, pre=300, post=64, nms_thr=0.7, min_size=4, size=SIZE):
    """one image: (A,2),(A,4) -> (<=post,4). Fg prob = softmax[1]; decode (Eq.2), clip, drop tiny, top-pre, NMS, top-post."""
    fg = softmax(scores)[:, 1]
    b = clip_boxes(decode(anchors, deltas), size)
    ok = np.flatnonzero(((b[:, 2] - b[:, 0]) >= min_size) & ((b[:, 3] - b[:, 1]) >= min_size))
    ok = ok[np.argsort(-fg[ok])[:pre]]
    keep = nms(b[ok], fg[ok], nms_thr)[:post]
    return b[ok[keep]]


# ---------------- head sampling + loss
def head_targets(props, gt, rng, per_img=32, max_fg=8, fg_thr=0.5):
    """Fast R-CNN minibatch: GT boxes appended to the proposals, <=25% fg (IOU>=0.5), rest bg (IOU<0.5). gt (G,5) [x0,y0,x1,y1,cls]."""
    if len(gt) == 0:
        rois = props; mx = np.zeros(len(rois)); am = np.zeros(len(rois), int)
    else:
        rois = np.vstack([props, gt[:, :4]])
        iou = iou_matrix(rois, gt[:, :4]); mx, am = iou.max(1), iou.argmax(1)
    fg = np.flatnonzero(mx >= fg_thr); bg = np.flatnonzero(mx < fg_thr)
    fg = rng.choice(fg, min(len(fg), max_fg), replace=False)
    bg = rng.choice(bg, min(len(bg), per_img - len(fg)), replace=False)
    idx = np.concatenate([fg, bg]).astype(int)
    lab = np.zeros(len(idx), int); tgt = np.zeros((len(idx), 4))
    if len(fg):
        lab[:len(fg)] = gt[am[fg], 4].astype(int) + 1
        tgt[:len(fg)] = encode(rois[fg], gt[am[fg], :4]) / STD
    return rois[idx], lab, tgt


def head_loss(cl, rg, lab, tgt):
    """softmax CE + smooth-L1 on the class-specific box of foreground RoIs, both / R (Fast R-CNN, lambda = 1)"""
    R = len(lab)
    p = softmax(cl)
    lc = -np.log(p[np.arange(R), lab] + 1e-12).mean()
    dcl = p.copy(); dcl[np.arange(R), lab] -= 1; dcl /= R
    drg = np.zeros_like(rg); lr = 0.0
    fg = np.flatnonzero(lab > 0)
    for k in fg:
        sl = slice(4 * lab[k], 4 * lab[k] + 4)
        l, gd = sl1(rg[k, sl] - tgt[k])
        lr += l.sum() / R; drg[k, sl] = gd / R
    return dict(loss=lc + lr, cls=lc, reg=lr, acc=float((p.argmax(1) == lab).mean()), nfg=int(len(fg))), dcl, drg


# ---------------- inference
def detect_one(cl, rg, rois, size=SIZE, score_thr=0.05, nms_thr=0.3):
    p = softmax(cl); dets = []
    for c in range(1, NCLS):
        m = np.flatnonzero(p[:, c] > score_thr)
        if not len(m):
            continue
        b = clip_boxes(decode(rois[m], rg[m, 4 * c:4 * c + 4] * STD), size)
        for i in nms(b, p[m, c], nms_thr):
            dets.append((*b[i], p[m[i], c], c - 1))
    return dets


def propose_batch(net, feat, pre=300, post=64):
    s, d = net.rpn_forward(feat)
    return [propose(s[n], d[n], net.anchors, pre, post) for n in range(len(s))]
