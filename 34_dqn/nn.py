"""Q-network in numpy with hand-written backward. Layers: Conv (im2col), Dense, ReLU, Flatten. float32 by default."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv:
    def __init__(s, cin, cout, k, stride, rng, dt):
        s.k, s.st = k, stride
        s.W = (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2.0 / (cin * k * k))).astype(dt)
        s.b = np.zeros(cout, dt)
        s.dW, s.db = np.zeros_like(s.W), np.zeros_like(s.b)
        s.need_dx = True

    def forward(s, x):
        N = x.shape[0]
        win = sliding_window_view(x, (s.k, s.k), axis=(2, 3))[:, :, ::s.st, ::s.st]  # N,C,oh,ow,k,k
        s.oh, s.ow = win.shape[2:4]
        s.cols = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(N * s.oh * s.ow, -1)
        s.xshape = x.shape
        out = s.cols @ s.W.reshape(len(s.W), -1).T + s.b
        return out.reshape(N, s.oh, s.ow, -1).transpose(0, 3, 1, 2)

    def backward(s, d):
        N, F = d.shape[:2]
        df = d.transpose(0, 2, 3, 1).reshape(-1, F)
        s.dW = (df.T @ s.cols).reshape(s.W.shape)
        s.db = df.sum(0)
        if not s.need_dx:
            return None
        C = s.xshape[1]
        dc = (df @ s.W.reshape(F, -1)).reshape(N, s.oh, s.ow, C, s.k, s.k)
        dx = np.zeros(s.xshape, d.dtype)
        for i in range(s.k):
            for j in range(s.k):
                dx[:, :, i:i + s.st * s.oh:s.st, j:j + s.st * s.ow:s.st] += dc[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dx

    params = property(lambda s: {"W": s.W, "b": s.b})
    grads = property(lambda s: {"W": s.dW, "b": s.db})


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


class Flatten:
    params, grads = {}, {}

    def forward(s, x):
        s.sh = x.shape
        return x.reshape(len(x), -1)

    def backward(s, d):
        return d.reshape(s.sh)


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


def paper_cnn(nout, seed=0, dt=np.float32, size=84, cin=4):
    """Section 4.1: conv 16 8x8 /4, ReLU, conv 32 4x4 /2, ReLU, FC 256, ReLU, FC nout."""
    r = np.random.default_rng(seed)
    c1, c2 = Conv(cin, 16, 8, 4, r, dt), Conv(16, 32, 4, 2, r, dt)
    c1.need_dx = False
    o = ((size - 8) // 4 + 1 - 4) // 2 + 1
    return QNet([c1, ReLU(), c2, ReLU(), Flatten(), Dense(32 * o * o, 256, r, dt), ReLU(), Dense(256, nout, r, dt)])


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
