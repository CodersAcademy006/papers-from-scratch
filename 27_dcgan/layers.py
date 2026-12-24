"""Layers for DCGAN in numpy, manual backward. conv / transposed conv through im2col, batchnorm, activations.
Every layer: forward(x, train) -> y, backward(dy) -> dx, grads stored in self.g (same keys as self.p)."""
import numpy as np


def im2col(x, k, s, p):
    N, C, H, W = x.shape
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    cols = np.empty((N, C, k, k, Ho, Wo), x.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = xp[:, :, i:i + s * Ho:s, j:j + s * Wo:s]
    return cols


def col2im(cols, shape, k, s, p):
    N, C, H, W = shape
    Ho, Wo = cols.shape[4], cols.shape[5]
    xp = np.zeros((N, C, H + 2 * p, W + 2 * p), cols.dtype)
    for i in range(k):
        for j in range(k):
            xp[:, :, i:i + s * Ho:s, j:j + s * Wo:s] += cols[:, :, i, j]
    return xp[:, :, p:p + H, p:p + W]


class Conv:
    """W (F, C, k, k): maps C channels to F, stride s, pad p, no bias (BN follows, as in the paper)."""
    def __init__(s_, cin, cout, k, stride, pad, rng, std=0.02, dtype=np.float32):
        s_.k, s_.s, s_.pd = k, stride, pad
        s_.p = {"W": (rng.standard_normal((cout, cin, k, k)) * std).astype(dtype)}; s_.g = {}

    def forward(s_, x, train=True):
        N = x.shape[0]; cols = im2col(x, s_.k, s_.s, s_.pd); F = s_.p["W"].shape[0]
        Ho, Wo = cols.shape[4:]; c2 = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, -1)
        y = c2 @ s_.p["W"].reshape(F, -1).T
        s_.c = (c2, x.shape, Ho, Wo); return y.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)

    def backward(s_, dy):
        c2, xs, Ho, Wo = s_.c; N, F = dy.shape[:2]; d2 = dy.transpose(0, 2, 3, 1).reshape(-1, F)
        s_.g["W"] = (d2.T @ c2).reshape(s_.p["W"].shape)
        dc = (d2 @ s_.p["W"].reshape(F, -1)).reshape(N, Ho, Wo, xs[1], s_.k, s_.k).transpose(0, 3, 4, 5, 1, 2)
        return col2im(dc, xs, s_.k, s_.s, s_.pd)


class ConvT:
    """Fractionally-strided conv. W (Cin, Cout, k, k). Output size (H-1)*s - 2p + k. It is the transpose of Conv, so forward = col2im."""
    def __init__(s_, cin, cout, k, stride, pad, rng, std=0.02, dtype=np.float32):
        s_.k, s_.s, s_.pd = k, stride, pad
        s_.p = {"W": (rng.standard_normal((cin, cout, k, k)) * std).astype(dtype)}; s_.g = {}

    def forward(s_, x, train=True):
        N, Ci, H, W = x.shape; Co = s_.p["W"].shape[1]; Ho, Wo = (H - 1) * s_.s - 2 * s_.pd + s_.k, (W - 1) * s_.s - 2 * s_.pd + s_.k
        x2 = x.transpose(0, 2, 3, 1).reshape(N * H * W, Ci)
        cols = (x2 @ s_.p["W"].reshape(Ci, -1)).reshape(N, H, W, Co, s_.k, s_.k).transpose(0, 3, 4, 5, 1, 2)
        s_.c = (x2, x.shape, (N, Co, Ho, Wo)); return col2im(cols, (N, Co, Ho, Wo), s_.k, s_.s, s_.pd)

    def backward(s_, dy):
        x2, xs, ys = s_.c; N, Ci, H, W = xs; dc = im2col(dy, s_.k, s_.s, s_.pd)
        d2 = dc.transpose(0, 4, 5, 1, 2, 3).reshape(N * H * W, -1)
        s_.g["W"] = (x2.T @ d2).reshape(s_.p["W"].shape)
        return (d2 @ s_.p["W"].reshape(Ci, -1).T).reshape(N, H, W, Ci).transpose(0, 3, 1, 2)


class Linear:
    def __init__(s_, nin, nout, rng, std=0.02, dtype=np.float32):
        s_.p = {"W": (rng.standard_normal((nin, nout)) * std).astype(dtype), "b": np.zeros(nout, dtype)}; s_.g = {}

    def forward(s_, x, train=True): s_.x = x; return x @ s_.p["W"] + s_.p["b"]

    def backward(s_, dy):
        s_.g["W"] = s_.x.T @ dy; s_.g["b"] = dy.sum(0); return dy @ s_.p["W"].T


class BN:
    """Batchnorm over (N,H,W) per channel (or over N for 2-D input). Batch stats in training, running stats in eval."""
    def __init__(s_, c, dtype=np.float32, eps=1e-5, mom=0.1):
        s_.p = {"gamma": np.ones(c, dtype), "beta": np.zeros(c, dtype)}; s_.g = {}
        s_.rm, s_.rv, s_.eps, s_.mom = np.zeros(c, dtype), np.ones(c, dtype), eps, mom

    def forward(s_, x, train=True):
        ax = (0,) if x.ndim == 2 else (0, 2, 3); sh = (1, -1) if x.ndim == 2 else (1, -1, 1, 1)
        if train:
            mu, var = x.mean(ax), x.var(ax); s_.rm += s_.mom * (mu - s_.rm); s_.rv += s_.mom * (var - s_.rv)
        else: mu, var = s_.rm, s_.rv
        s_.inv = 1 / np.sqrt(var + s_.eps); s_.xh = (x - mu.reshape(sh)) * s_.inv.reshape(sh); s_.ax, s_.sh = ax, sh
        return s_.p["gamma"].reshape(sh) * s_.xh + s_.p["beta"].reshape(sh)

    def backward(s_, dy):
        ax, sh = s_.ax, s_.sh; m = dy.size // dy.shape[1]
        s_.g["gamma"] = (dy * s_.xh).sum(ax); s_.g["beta"] = dy.sum(ax)
        dxh = dy * s_.p["gamma"].reshape(sh)
        return s_.inv.reshape(sh) / m * (m * dxh - dxh.sum(ax).reshape(sh) - s_.xh * (dxh * s_.xh).sum(ax).reshape(sh))


class Act:
    """kind: relu | lrelu (slope 0.2, as in the paper) | tanh | reshape handled by Reshape."""
    def __init__(s_, kind): s_.kind = kind; s_.p = {}; s_.g = {}

    def forward(s_, x, train=True):
        if s_.kind == "relu": s_.m = x > 0; return x * s_.m
        if s_.kind == "lrelu": s_.m = x > 0; return np.where(s_.m, x, 0.2 * x)
        s_.y = np.tanh(x); return s_.y

    def backward(s_, dy):
        if s_.kind == "relu": return dy * s_.m
        if s_.kind == "lrelu": return np.where(s_.m, dy, 0.2 * dy)
        return dy * (1 - s_.y ** 2)


class Reshape:
    def __init__(s_, shape): s_.shape = shape; s_.p = {}; s_.g = {}

    def forward(s_, x, train=True): s_.old = x.shape; return x.reshape(len(x), *s_.shape)

    def backward(s_, dy): return dy.reshape(s_.old)


class Seq:
    def __init__(s_, layers): s_.layers = layers

    def forward(s_, x, train=True):
        for l in s_.layers: x = l.forward(x, train)
        return x

    def backward(s_, dy):
        for l in reversed(s_.layers): dy = l.backward(dy)
        return dy

    def params(s_):
        """(name, param array, grad dict, key) for every trainable tensor."""
        return [(f"{i}.{type(l).__name__}.{k}", v, l.g, k) for i, l in enumerate(s_.layers) for k, v in l.p.items()]
