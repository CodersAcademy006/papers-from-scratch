"""Layers for the StyleGAN numpy port, manual backward. Every layer: forward(x) -> y, backward(dy) -> dx; grads in self.g (same keys as self.p).
Image tensors are (N,C,H,W). AdaIN and NoiseAdd carry their side inputs as attributes (style, noise) set by the generator before forward."""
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
    """W (F,C,k,k), bias b (F,). He init (ponytail: no equalized-lr runtime scaling, paper uses it)."""
    def __init__(s_, cin, cout, k, stride, pad, rng, dtype=np.float32):
        s_.k, s_.s, s_.pd = k, stride, pad
        s_.p = {"W": (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2.0 / (cin * k * k))).astype(dtype), "b": np.zeros(cout, dtype)}; s_.g = {}

    def forward(s_, x):
        N = x.shape[0]; cols = im2col(x, s_.k, s_.s, s_.pd); F = s_.p["W"].shape[0]
        Ho, Wo = cols.shape[4:]; c2 = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, -1)
        y = c2 @ s_.p["W"].reshape(F, -1).T + s_.p["b"]
        s_.c = (c2, x.shape, Ho, Wo); return y.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)

    def backward(s_, dy):
        c2, xs, Ho, Wo = s_.c; N, F = dy.shape[:2]; d2 = dy.transpose(0, 2, 3, 1).reshape(-1, F)
        s_.g["W"] = (d2.T @ c2).reshape(s_.p["W"].shape); s_.g["b"] = d2.sum(0)
        dc = (d2 @ s_.p["W"].reshape(F, -1)).reshape(N, Ho, Wo, xs[1], s_.k, s_.k).transpose(0, 3, 4, 5, 1, 2)
        return col2im(dc, xs, s_.k, s_.s, s_.pd)


class Linear:
    def __init__(s_, nin, nout, rng, gain=2.0, dtype=np.float32, b_init=None):
        b = np.zeros(nout, dtype) if b_init is None else np.asarray(b_init, dtype)
        s_.p = {"W": (rng.standard_normal((nin, nout)) * np.sqrt(gain / nin)).astype(dtype), "b": b}; s_.g = {}

    def forward(s_, x): s_.x = x; return x @ s_.p["W"] + s_.p["b"]

    def backward(s_, dy):
        s_.g["W"] = s_.x.T @ dy; s_.g["b"] = dy.sum(0); return dy @ s_.p["W"].T


class LReLU:
    p = {}; g = {}
    def forward(s_, x): s_.m = x > 0; return np.where(s_.m, x, 0.2 * x)
    def backward(s_, dy): return np.where(s_.m, dy, 0.2 * dy)


class Flatten:
    p = {}; g = {}
    def forward(s_, x): s_.sh = x.shape; return x.reshape(len(x), -1)
    def backward(s_, dy): return dy.reshape(s_.sh)


class Up:
    """Nearest-neighbour 2x upsample (paper uses bilinear after the first conv; ponytail: nearest)."""
    p = {}; g = {}
    def forward(s_, x): return x.repeat(2, 2).repeat(2, 3)
    def backward(s_, dy): N, C, H, W = dy.shape; return dy.reshape(N, C, H // 2, 2, W // 2, 2).sum((3, 5))


class Const:
    """Learned 4x4 starting tensor (paper Fig 1b). forward(N) tiles it over the batch. Init randn: the paper's ones-init makes the
    first instance norm see zero variance until noise is learned, which blows up the 1/sqrt(var) gradient."""
    def __init__(s_, c, hw, rng, dtype=np.float32):
        s_.p = {"c": rng.standard_normal((c, hw, hw)).astype(dtype)}; s_.g = {}

    def forward(s_, n): s_.n = n; return np.repeat(s_.p["c"][None], n, 0)
    def backward(s_, dy): s_.g["c"] = dy.sum(0); return None


class NoiseAdd:
    """x + B[c] * n, n ~ N(0,1) of shape (N,1,H,W) shared across channels, B learned per channel, init 0 (paper)."""
    def __init__(s_, c, rng, dtype=np.float32):
        s_.p = {"B": np.zeros(c, dtype)}; s_.g = {}; s_.rng, s_.fixed = rng, None

    def forward(s_, x):
        N, C, H, W = x.shape
        s_.n = s_.fixed if s_.fixed is not None else s_.rng.standard_normal((N, 1, H, W)).astype(x.dtype)
        return x + s_.p["B"].reshape(1, -1, 1, 1) * s_.n

    def backward(s_, dy): s_.g["B"] = (dy * s_.n).sum((0, 2, 3)); return dy


class AdaIN:
    """y = ys * (x - mu)/sigma + yb, mu/sigma per sample and channel over (H,W); style (N,2C) = [ys | yb] is set in s_.style.
    backward stores s_.dstyle."""
    eps = 1e-5
    p = {}; g = {}
    def forward(s_, x):
        C = x.shape[1]; mu = x.mean((2, 3), keepdims=True); var = x.var((2, 3), keepdims=True)
        s_.inv = 1 / np.sqrt(var + s_.eps); s_.xn = (x - mu) * s_.inv
        s_.ys = s_.style[:, :C, None, None]; yb = s_.style[:, C:, None, None]
        return s_.ys * s_.xn + yb

    def backward(s_, dy):
        s_.dstyle = np.concatenate([(dy * s_.xn).sum((2, 3)), dy.sum((2, 3))], 1)
        dxn = dy * s_.ys
        return s_.inv * (dxn - dxn.mean((2, 3), keepdims=True) - s_.xn * (dxn * s_.xn).mean((2, 3), keepdims=True))


class Seq:
    def __init__(s_, layers): s_.layers = layers

    def forward(s_, x):
        for l in s_.layers: x = l.forward(x)
        return x

    def backward(s_, dy):
        for l in reversed(s_.layers): dy = l.backward(dy)
        return dy

    def params(s_, prefix=""):
        return [(f"{prefix}{i}.{type(l).__name__}.{k}", v, l.g, k) for i, l in enumerate(s_.layers) for k, v in l.p.items()]
