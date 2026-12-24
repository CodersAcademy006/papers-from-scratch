"""WaveNet (van den Oord et al. 2016, arXiv 1609.03499) in pure numpy with hand-written backward.

Layout: activations are (B, T, C). Model = one-hot(256 mu-law) -> causal conv k=2 (implemented as two embedding tables)
-> L residual blocks [dilated causal conv k=2 -> tanh(f) * sigmoid(g) -> 1x1 residual + 1x1 skip]
-> sum of skips -> ReLU -> 1x1 -> ReLU -> 1x1 -> 256-way softmax.   Eq. (2) of the paper.
logits[:, t] predicts sample x[:, t+1] from x[:, :t+1] only (causal).
Also: Adam, mu-law, and the fast generation (per-layer queue) of Fast WaveNet (Paine et al. 2016), which the paper's sampling relies on.
"""
import numpy as np


# ---------------------------------------------------------------- mu-law (paper Eq. 1)
def mulaw_encode(x, q=256):
    mu = q - 1
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return np.minimum(((y + 1) / 2 * mu + 0.5).astype(np.int64), mu)


def mulaw_decode(i, q=256):
    mu = q - 1
    y = 2.0 * i / mu - 1
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


def dilations(blocks, max_d, undilated=False):
    """dilation pattern 1,2,4,..,max_d repeated `blocks` times. undilated=True keeps the same layer count with d=1 everywhere."""
    d = [2 ** i for i in range(int(np.log2(max_d)) + 1)] * blocks
    return [1] * len(d) if undilated else d


def receptive_field(dil):
    # input conv (k=2) sees 2 samples, each dilated k=2 layer adds d more
    return 2 + sum(dil)


# ---------------------------------------------------------------- init / params
def init_params(rng, dil, C=32, S=64, Q=256, dtype=np.float64):
    L = len(dil)
    n = lambda *s, sc=1.0: (rng.standard_normal(s) * sc).astype(dtype)
    P = {"E0": n(Q, C, sc=0.5), "E1": n(Q, C, sc=0.5)}
    for l in range(L):
        P[f"Wc0_{l}"] = n(C, 2 * C, sc=1 / np.sqrt(2 * C))
        P[f"Wc1_{l}"] = n(C, 2 * C, sc=1 / np.sqrt(2 * C))
        P[f"bc_{l}"] = np.zeros(2 * C, dtype)
        P[f"Wr_{l}"] = n(C, C, sc=0.5 / np.sqrt(C))      # small residual branch: stable deep stack at init
        P[f"br_{l}"] = np.zeros(C, dtype)
        P[f"Ws_{l}"] = n(C, S, sc=1 / np.sqrt(C * L))     # skip sum of L terms keeps unit-ish scale
        P[f"bs_{l}"] = np.zeros(S, dtype)
    P["W1"] = n(S, S, sc=np.sqrt(2 / S)); P["b1"] = np.zeros(S, dtype)
    P["W2"] = n(S, Q, sc=0.1 / np.sqrt(S)); P["b2"] = np.zeros(Q, dtype)
    return P


def n_params(P):
    return int(sum(v.size for v in P.values()))


def _shift(h, d):
    """out[:, t] = h[:, t-d], zeros for t < d (left zero padding = causal)."""
    o = np.zeros_like(h)
    if d < h.shape[1]:
        o[:, d:] = h[:, :-d]
    return o


def _sig(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))


# ---------------------------------------------------------------- forward / backward
def forward(P, x, dil):
    """x: (B, T) int mu-law indices (inputs). returns logits (B, T, Q) and cache."""
    B, T = x.shape
    h = P["E1"][x].copy()
    h[:, 1:] += P["E0"][x[:, :-1]]
    skip = 0.0
    cache = []
    for l, d in enumerate(dil):
        xs = _shift(h, d)
        a = xs @ P[f"Wc0_{l}"] + h @ P[f"Wc1_{l}"] + P[f"bc_{l}"]
        C = h.shape[-1]
        tf = np.tanh(a[..., :C]); sg = _sig(a[..., C:])
        z = tf * sg
        r = z @ P[f"Wr_{l}"] + P[f"br_{l}"]
        s = z @ P[f"Ws_{l}"] + P[f"bs_{l}"]
        cache.append((h, xs, tf, sg, z))
        h = h + r
        skip = skip + s
    u = np.maximum(skip, 0)
    v = u @ P["W1"] + P["b1"]
    w = np.maximum(v, 0)
    logits = w @ P["W2"] + P["b2"]
    return logits, (x, cache, skip, u, v, w)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def nll(logits, y, mask=None):
    """mean cross entropy in nats over (masked) positions; y: (B, T) targets."""
    z = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(z).sum(-1))
    ll = np.take_along_axis(z, y[..., None], -1)[..., 0] - lse
    if mask is None:
        return float(-ll.mean())
    return float(-(ll * mask).sum() / mask.sum())


def backward(P, cache_all, y, dil, mask=None, bug=None):
    """gradient of mean masked NLL. `bug` injects a known mistake (only for negative controls in test_gradcheck.py)."""
    x, cache, skip, u, v, w = cache_all
    B, T = x.shape
    Q = P["W2"].shape[1]
    G = {}
    p = softmax(w @ P["W2"] + P["b2"])
    dlog = p.copy()
    np.put_along_axis(dlog, y[..., None], np.take_along_axis(dlog, y[..., None], -1) - 1, -1)
    m = np.ones((B, T)) if mask is None else mask
    dlog = dlog * (m / m.sum())[..., None]
    f2 = lambda a: a.reshape(-1, a.shape[-1])
    G["W2"] = f2(w).T @ f2(dlog); G["b2"] = f2(dlog).sum(0)
    dw = dlog @ P["W2"].T
    dv = dw * (v > 0)
    G["W1"] = f2(u).T @ f2(dv); G["b1"] = f2(dv).sum(0)
    du = dv @ P["W1"].T
    dskip = du * (skip > 0)
    dh = np.zeros_like(cache[-1][0])
    # the last block's residual output feeds nothing but is not used by the head, so dh starts at zero
    for l in reversed(range(len(dil))):
        d = dil[l]
        h, xs, tf, sg, z = cache[l]
        C = h.shape[-1]
        dr = dh
        G[f"Wr_{l}"] = f2(z).T @ f2(dr); G[f"br_{l}"] = f2(dr).sum(0)
        G[f"Ws_{l}"] = f2(z).T @ f2(dskip); G[f"bs_{l}"] = f2(dskip).sum(0)
        dz = dr @ P[f"Wr_{l}"].T + (0 if bug == "no_skip_into_z" else dskip @ P[f"Ws_{l}"].T)
        dtf = dz * sg
        dsg = dz * tf
        daf = dtf * (1 - tf ** 2)
        dag = dsg * (1.0 if bug == "no_sigmoid_deriv" else sg * (1 - sg))
        da = np.concatenate([daf, dag], -1)
        G[f"Wc1_{l}"] = f2(h).T @ f2(da); G[f"Wc0_{l}"] = f2(xs).T @ f2(da); G[f"bc_{l}"] = f2(da).sum(0)
        dxs = da @ P[f"Wc0_{l}"].T
        dh_in = dh + da @ P[f"Wc1_{l}"].T
        dd = 1 if bug == "wrong_shift" else d  # bug: undo the shift with the wrong dilation
        if dd < T:
            dh_in[:, :T - dd] += dxs[:, dd:]
        dh = dh_in
    # embedding gradients as one-hot matmuls (np.add.at is ~10x slower)
    oh = np.zeros((B * T, Q), dh.dtype); oh[np.arange(B * T), x.ravel()] = 1
    G["E1"] = oh.T @ dh.reshape(B * T, -1)
    oh0 = np.zeros((B, T, Q), dh.dtype); oh0[np.arange(B)[:, None], np.arange(1, T)[None, :], x[:, :-1]] = 1   # E0 sees x[t-1] at position t
    G["E0"] = oh0.reshape(B * T, Q).T @ dh.reshape(B * T, -1)
    return G


def loss_and_grads(P, x, y, dil, mask=None, bug=None):
    logits, c = forward(P, x, dil)
    return nll(logits, y, mask), backward(P, c, y, dil, mask, bug), logits


# ---------------------------------------------------------------- Adam
class Adam:
    def __init__(self, P, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in P.items()}; self.v = {k: np.zeros_like(v) for k, v in P.items()}

    def step(self, P, G, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k in P:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * G[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * G[k] ** 2
            P[k] -= lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


# ---------------------------------------------------------------- generation
class FastGen:
    """Queue-cached generation: each layer keeps a ring buffer of its last `d` inputs, so one new sample costs O(L) matmuls
    of size C instead of re-running the whole receptive field. State equals the zero padding of the batch forward."""

    def __init__(self, P, dil):
        self.P, self.dil = P, dil
        C = P["E0"].shape[1]
        self.q = [np.zeros((d, C), P["E0"].dtype) for d in dil]
        self.ptr = [0] * len(dil)
        self.prev = None

    def step(self, xt):
        P = self.P
        h = P["E1"][xt].copy()
        if self.prev is not None:
            h += P["E0"][self.prev]
        self.prev = xt
        skip = 0.0
        C = h.shape[0]
        for l, d in enumerate(self.dil):
            old = self.q[l][self.ptr[l]].copy()          # input of this layer d steps ago (zeros before start)
            self.q[l][self.ptr[l]] = h
            self.ptr[l] = (self.ptr[l] + 1) % d
            a = old @ P[f"Wc0_{l}"] + h @ P[f"Wc1_{l}"] + P[f"bc_{l}"]
            z = np.tanh(a[:C]) * _sig(a[C:])
            h = h + z @ P[f"Wr_{l}"] + P[f"br_{l}"]
            skip = skip + z @ P[f"Ws_{l}"] + P[f"bs_{l}"]
        w = np.maximum(np.maximum(skip, 0) @ P["W1"] + P["b1"], 0)
        return w @ P["W2"] + P["b2"]


def sample_idx(logits, u, temp=1.0):
    """inverse-CDF draw with a given uniform u, so fast and slow generation can share the same randomness."""
    p = softmax(logits / temp)
    return int(min(np.searchsorted(np.cumsum(p), u), len(p) - 1))


def generate_fast(P, dil, n, us, first=128, temp=1.0):
    g = FastGen(P, dil); xs = [first]; lg = []
    for t in range(n):
        l = g.step(xs[-1]); lg.append(l); xs.append(sample_idx(l, us[t], temp))
    return np.array(xs), np.array(lg)


def generate_slow(P, dil, n, us, first=128, temp=1.0):
    """reference: re-run the full forward on the whole history for every new sample."""
    xs = [first]; lg = []
    for t in range(n):
        l = forward(P, np.array(xs)[None], dil)[0][0, -1]; lg.append(l); xs.append(sample_idx(l, us[t], temp))
    return np.array(xs), np.array(lg)
