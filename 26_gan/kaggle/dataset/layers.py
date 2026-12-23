"""
Hand-written layers for 26_gan. numpy only, no autodiff.
Every layer: forward(x) caches what backward needs; backward(dy) returns dx and
stores parameter gradients in self.g (same keys as self.p).
Batch convention: x is (m, features). Losses are means over the batch, so the
1/m lives in the loss gradient, not in the layers.
"""
import numpy as np

DTYPE = np.float64  # train.py sets float32 for speed; gradcheck stays float64


class Linear:
    def __init__(self, n_in, n_out, rng, std=None):
        std = np.sqrt(2.0 / n_in) if std is None else std
        self.p = {"W": rng.normal(0.0, std, (n_in, n_out)).astype(DTYPE), "b": np.zeros(n_out, DTYPE)}
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}

    def forward(self, x):
        self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, dy):
        self.g["W"] = self.x.T @ dy
        self.g["b"] = dy.sum(0)
        return dy @ self.p["W"].T


class Maxout:
    """Goodfellow et al. 2013: h_i = max_j (x W_ij + b_ij) over k linear pieces.
    One matmul to n_units*k pieces, reshape, max over the piece axis.
    Backward routes the gradient to the argmax piece only (ties: first max)."""

    def __init__(self, n_in, n_units, k, rng):
        self.n_units, self.k = n_units, k
        self.p = {"W": rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_units * k)).astype(DTYPE),
                  "b": np.zeros(n_units * k, DTYPE)}
        self.g = {kk: np.zeros_like(v) for kk, v in self.p.items()}

    def forward(self, x):
        self.x = x
        z = (x @ self.p["W"] + self.p["b"]).reshape(x.shape[0], self.n_units, self.k)
        self.arg = z.argmax(2)
        return np.take_along_axis(z, self.arg[:, :, None], 2)[:, :, 0]

    def backward(self, dy):
        m = dy.shape[0]
        dz = np.zeros((m, self.n_units, self.k), dtype=dy.dtype)
        np.put_along_axis(dz, self.arg[:, :, None], dy[:, :, None], 2)
        dz = dz.reshape(m, -1)
        self.g["W"] = self.x.T @ dz
        self.g["b"] = dz.sum(0)
        return dz @ self.p["W"].T


class ReLU:
    p, g = {}, {}

    def forward(self, x):
        self.m = x > 0
        return x * self.m

    def backward(self, dy):
        return dy * self.m


class Sigmoid:
    p, g = {}, {}

    def forward(self, x):
        self.y = 0.5 * (1.0 + np.tanh(0.5 * x))  # overflow-free
        return self.y

    def backward(self, dy):
        return dy * self.y * (1.0 - self.y)


class Dropout:
    """Inverted dropout. freeze=True re-uses the last mask (needed for gradcheck,
    otherwise the finite difference compares two different random functions)."""
    p, g = {}, {}

    def __init__(self, keep, rng):
        self.keep, self.rng, self.train, self.freeze = keep, rng, True, False
        self.mask = None

    def forward(self, x):
        if not self.train or self.keep >= 1.0:
            self.mask = None
            return x
        if not (self.freeze and self.mask is not None):
            self.mask = ((self.rng.random(x.shape) < self.keep) / self.keep).astype(x.dtype)
        return x * self.mask

    def backward(self, dy):
        return dy if self.mask is None else dy * self.mask


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, dy):
        for l in reversed(self.layers):
            dy = l.backward(dy)
        return dy

    def set_train(self, flag):
        for l in self.layers:
            if isinstance(l, Dropout):
                l.train = flag

    def set_freeze(self, flag):
        for l in self.layers:
            if isinstance(l, Dropout):
                l.freeze = flag

    def params(self):
        """list of (name, param array, grad dict, key); params updated in place."""
        return [(f"{i}.{type(l).__name__}.{k}", l.p[k], l.g, k)
                for i, l in enumerate(self.layers) for k in l.p]
