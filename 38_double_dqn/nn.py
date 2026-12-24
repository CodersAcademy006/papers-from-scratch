"""Q-network in numpy with hand-written backward (from 34_dqn nn.py, MLP only). Layers: Dense, ReLU. float32 by default."""
import numpy as np


class Dense:
    def __init__(s, nin, nout, rng, dt):
        s.W = (rng.standard_normal((nin, nout)) * np.sqrt(2.0 / nin)).astype(dt)
        s.b = np.zeros(nout, dt)
        s.dW, s.db = np.zeros_like(s.W), np.zeros_like(s.b)

    def forward(s, x):
        s.x = x
        return x @ s.W + s.b

    def backward(s, d):
        s.dW, s.db = s.x.T @ d, d.sum(0)
        return d @ s.W.T

    params = property(lambda s: {"W": s.W, "b": s.b})
    grads = property(lambda s: {"W": s.dW, "b": s.db})


class ReLU:
    params, grads = {}, {}

    def forward(s, x):
        s.m = x > 0
        return x * s.m

    def backward(s, d):
        return d * s.m


class QNet:
    def __init__(s, layers):
        s.layers = layers

    def forward(s, x):
        for l in s.layers:
            x = l.forward(x)
        return x

    def backward(s, d):
        for l in reversed(s.layers):
            d = l.backward(d)
            if d is None:
                break

    def param_list(s):
        return [(f"L{i}.{k}", l.params[k], l.grads[k]) for i, l in enumerate(s.layers) for k in l.params]


def mlp(nin, nout, hidden=(64, 64), seed=0, dt=np.float32):
    r = np.random.default_rng(seed); L, d = [], nin
    for h in hidden:
        L += [Dense(d, h, r, dt), ReLU()]; d = h
    return QNet(L + [Dense(d, nout, r, dt)])


def td_loss(net, s, a, y):
    """L = 0.5 * mean_i (y_i - Q(s_i, a_i))^2, y treated as a constant (Eq. 3, no gradient through the target)."""
    q = net.forward(s); n = len(a); i = np.arange(n)
    diff = q[i, a] - y
    dq = np.zeros_like(q); dq[i, a] = diff / n
    net.backward(dq)
    return 0.5 * float(np.mean(diff ** 2)), q


class RMSProp:
    def __init__(s, net, lr, rho=0.95, eps=1e-2):
        s.net, s.lr, s.rho, s.eps = net, lr, rho, eps
        s.v = {f"L{i}.{k}": np.zeros_like(v) for i, l in enumerate(net.layers) for k, v in l.params.items()}

    def step(s):
        gn = 0.0
        for n, p, g in s.net.param_list():
            s.v[n] = s.rho * s.v[n] + (1 - s.rho) * g * g
            p -= (s.lr * g / np.sqrt(s.v[n] + s.eps)).astype(p.dtype)
            gn += float((g.astype(np.float64) ** 2).sum())
        return gn ** 0.5
