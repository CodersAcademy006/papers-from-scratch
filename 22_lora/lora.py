"""LoRA (Hu et al. 2021, arXiv 2106.09685) from scratch in numpy, manual backward.
Linear layer: y = x (W0 + s*B A)^T + b, W0 (out,in) frozen, B (out,r) init 0, A (r,in) gaussian, s = alpha/r (paper Sec 4.1)."""
import numpy as np


class Lin:
    def __init__(s, W, b):
        s.W, s.b, s.r, s.train = W, b, 0, set()

    def add_lora(s, r, alpha, rng, b_std=0.0):
        out, inn = s.W.shape
        s.r, s.alpha, s.scale = r, alpha, alpha / r
        s.A = rng.standard_normal((r, inn)) / np.sqrt(inn)  # gaussian A
        s.B = rng.standard_normal((out, r)) * b_std if b_std else np.zeros((out, r))  # B = 0 so dW = 0 at start

    def forward(s, x):
        s.x = x
        y = x @ s.W.T + s.b
        if s.r:
            s.h = x @ s.A.T
            y = y + s.scale * (s.h @ s.B.T)
        return y

    def backward(s, dy):
        g = {}
        dx = dy @ s.W
        if 'W' in s.train: g['W'] = dy.T @ s.x
        if 'b' in s.train: g['b'] = dy.sum(0)
        if s.r:
            dh = s.scale * (dy @ s.B)  # dL/dh with h = x A^T
            if 'B' in s.train: g['B'] = s.scale * (dy.T @ s.h)
            if 'A' in s.train: g['A'] = dh.T @ s.x
            dx = dx + dh @ s.A
        return dx, g

    def delta(s):
        return s.scale * (s.B @ s.A) if s.r else np.zeros_like(s.W)

    def merged(s):
        """Plain layer with W0 + s*B A: no extra compute at inference."""
        return Lin(s.W + s.delta(), s.b)

    def params(s):
        return {n: getattr(s, n) for n in sorted(s.train)}


class MLP:
    def __init__(s, sizes, rng):
        s.layers = [Lin(rng.standard_normal((o, i)) * np.sqrt(2.0 / i), np.zeros(o)) for i, o in zip(sizes[:-1], sizes[1:])]

    def forward(s, x):
        s.masks = []
        for k, L in enumerate(s.layers):
            x = L.forward(x)
            if k < len(s.layers) - 1:
                m = x > 0
                s.masks.append(m)
                x = x * m
        return x

    def backward(s, dlog):
        gs = [None] * len(s.layers)
        d = dlog
        for k in range(len(s.layers) - 1, -1, -1):
            if k < len(s.layers) - 1: d = d * s.masks[k]
            d, gs[k] = s.layers[k].backward(d)
        s.dx = d
        return gs

    def merged(s):
        m = MLP.__new__(MLP)
        m.layers = [L.merged() for L in s.layers]
        return m

    def clone_plain(s):
        m = MLP.__new__(MLP)
        m.layers = [Lin(L.W + L.delta(), L.b.copy()) for L in s.layers]
        return m

    def n_trainable(s):
        return sum(p.size for L in s.layers for p in L.params().values())

    def n_total(s):
        return sum(L.W.size + L.b.size + (L.A.size + L.B.size if L.r else 0) for L in s.layers)


def ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    n = len(y)
    loss = -lp[np.arange(n), y].mean()
    p = np.exp(lp)
    p[np.arange(n), y] -= 1
    return loss, p / n


def set_mode(m, mode, rng=None, r=4, alpha=16., b_std=0.0):
    """full: all W,b. last: last layer W,b. lora: freeze W0,b, train A,B on all layers. Returns a new model."""
    m = m.clone_plain()
    for k, L in enumerate(m.layers):
        L.train = set()
        if mode == 'full': L.train = {'W', 'b'}
        elif mode == 'last' and k == len(m.layers) - 1: L.train = {'W', 'b'}
        elif mode == 'lora':
            L.add_lora(r, alpha, rng, b_std)
            L.train = {'A', 'B'}
    return m


class Adam:
    def __init__(s, model, lr, b1=0.9, b2=0.999, eps=1e-8):
        s.model, s.lr, s.b1, s.b2, s.eps, s.t = model, lr, b1, b2, eps, 0
        s.m, s.v = {}, {}

    def step(s, gs):
        s.t += 1
        for k, (L, g) in enumerate(zip(s.model.layers, gs)):
            for n, gr in g.items():
                key = (k, n)
                p = getattr(L, n)
                m = s.m[key] = s.b1 * s.m.get(key, 0) + (1 - s.b1) * gr
                v = s.v[key] = s.b2 * s.v.get(key, 0) + (1 - s.b2) * gr * gr
                p -= s.lr * (m / (1 - s.b1 ** s.t)) / (np.sqrt(v / (1 - s.b2 ** s.t)) + s.eps)  # in place


def grad_norm(gs):
    return float(np.sqrt(sum((x * x).sum() for g in gs for x in g.values())))


def accuracy(m, X, y, bs=5000):
    return float(np.mean(np.concatenate([m.forward(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)]) == y))
