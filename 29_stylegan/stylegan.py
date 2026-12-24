"""StyleGAN (arXiv 1812.04948) scaled down: 16x16 grayscale, numpy, manual backward.
Generator: pixel-normed z -> mapping MLP -> w -> per-layer affine A -> AdaIN; learned 4x4 const input; per-pixel noise with per-channel scale;
style mixing regularisation (two w's, switch at a random layer). Discriminator: small strided conv net. Loss: non-saturating logistic.
Deviations from the paper are listed in JOURNAL.md (no progressive growing, no equalized lr, no R1/minibatch-stddev, nearest upsample, 4 mapping layers)."""
import numpy as np
from layers import Conv, Linear, LReLU, Flatten, Up, Const, NoiseAdd, AdaIN, Seq


def pixelnorm(z): return z / np.sqrt((z ** 2).mean(1, keepdims=True) + 1e-8)


class Generator:
    def __init__(s, rng, zdim=32, dw=32, n_map=4, use_map=True, ch=(32, 32, 16), dtype=np.float32):
        s.zdim, s.dw, s.use_map, s.ch = zdim, dw, use_map, ch
        if not use_map: assert zdim == dw, "without mapping w = pixelnorm(z)"
        s.map = [] if not use_map else [Linear(zdim if i == 0 else dw, dw, rng, dtype=dtype) for i in range(n_map)]
        s.mact = [LReLU() for _ in s.map]
        s.ops, s.styles_c, k = [("const", Const(ch[0], 4, rng, dtype), None)], [], 0   # (kind, layer, style index)

        def step(c):  # noise -> lrelu -> AdaIN with style k
            nonlocal k
            s.ops += [("noise", NoiseAdd(c, rng, dtype), None), ("act", LReLU(), None), ("adain", AdaIN(), k)]
            s.styles_c.append(c); k += 1
        step(ch[0]); s.ops.append(("conv", Conv(ch[0], ch[0], 3, 1, 1, rng, dtype), None)); step(ch[0])
        for r in (1, 2):
            s.ops += [("up", Up(), None), ("conv", Conv(ch[r - 1], ch[r], 3, 1, 1, rng, dtype), None)]; step(ch[r])
            s.ops.append(("conv", Conv(ch[r], ch[r], 3, 1, 1, rng, dtype), None)); step(ch[r])
        s.ops.append(("conv", Conv(ch[2], 1, 1, 1, 0, rng, dtype), None))                  # toRGB, linear
        s.L = len(s.styles_c)                                                                # 6 style injections: 4x4 x2, 8x8 x2, 16x16 x2
        s.A = [Linear(dw, 2 * c, rng, gain=1.0, dtype=dtype, b_init=np.r_[np.ones(c), np.zeros(c)]) for c in s.styles_c]
        s.noise_layers = [l for n, l, _ in s.ops if n == "noise"]

    def params(s):
        out = []
        for i, l in enumerate(s.map): out += [(f"map.{i}.{k}", v, l.g, k) for k, v in l.p.items()]
        for i, l in enumerate(s.A): out += [(f"A.{i}.{k}", v, l.g, k) for k, v in l.p.items()]
        for i, (n, l, _) in enumerate(s.ops): out += [(f"syn.{i}.{n}.{k}", v, l.g, k) for k, v in l.p.items()]
        return out

    def to_w(s, z):
        w = pixelnorm(z)
        for l, a in zip(s.map, s.mact): w = a.forward(l.forward(w))
        return w

    def synth(s, ws, noise=None):
        """ws: list of L (N,dw) arrays. noise: None (fresh) or list of fixed (N,1,H,W) arrays. Caches for backward."""
        N = ws[0].shape[0]; styles = [A.forward(w) for A, w in zip(s.A, ws)]; x, ni = None, 0
        for n, l, k in s.ops:
            if n == "const": x = l.forward(N); continue
            if n == "noise": l.fixed = None if noise is None else noise[ni]; ni += 1
            if n == "adain": l.style = styles[k]
            x = l.forward(x)
        return x

    def forward(s, z, z2=None, cross=None, noise=None):
        """z2/cross: style mixing, layers < cross use w(z), layers >= cross use w(z2)."""
        m = len(z); s._mix = z2 is not None; s._cross = cross; s._m = m
        w = s.to_w(np.concatenate([z, z2]) if s._mix else z)
        s.w = w
        ws = [w] * s.L if not s._mix else [w[:m] if k < cross else w[m:] for k in range(s.L)]
        return s.synth(ws, noise)

    def route(s, dws):
        """Sum per-layer dw into the dw of the (mapped) batch. Separate method so a negative control can break it."""
        if not s._mix: return sum(dws)
        d = np.zeros((2 * s._m, dws[0].shape[1]), dws[0].dtype)
        for k, dk in enumerate(dws):
            if k < s._cross: d[:s._m] += dk
            else: d[s._m:] += dk
        return d

    def backward(s, dimg):
        dws = [None] * s.L; dx = dimg
        for n, l, k in reversed(s.ops):
            dx = l.backward(dx)
            if n == "adain": dws[k] = s.A[k].backward(l.dstyle)
        dw = s.route(dws)
        if s.use_map:
            for l, a in zip(reversed(s.map), reversed(s.mact)): dw = l.backward(a.backward(dw))


class Discriminator(Seq):
    def __init__(s, rng, c=(16, 32, 32), dtype=np.float32):
        super().__init__([Conv(1, c[0], 3, 1, 1, rng, dtype), LReLU(), Conv(c[0], c[1], 3, 2, 1, rng, dtype), LReLU(),
                          Conv(c[1], c[2], 3, 2, 1, rng, dtype), LReLU(), Flatten(), Linear(c[2] * 16, 1, rng, dtype=dtype)])


def sigmoid(x): return 1 / (1 + np.exp(-x))
def softplus(x): return np.logaddexp(0, x)


def d_loss_and_grads(D, xr, xf):
    """Non-saturating D loss softplus(-D(real)) + softplus(D(fake)), batch mean. One D pass over [real; fake] (D has no batchnorm)."""
    m = len(xr); o = D.forward(np.concatenate([xr, xf]))[:, 0]
    loss = softplus(-o[:m]).mean() + softplus(o[m:]).mean()
    do = np.concatenate([-sigmoid(-o[:m]), sigmoid(o[m:])]) / m
    D.backward(do[:, None]); return float(loss), o[:m], o[m:]


def g_loss_dx(D, xf):
    """Non-saturating G loss softplus(-D(fake)); returns loss and dL/dfake (D grads left in D.g, ignored)."""
    o = D.forward(xf)[:, 0]; m = len(xf)
    return float(softplus(-o).mean()), D.backward((-sigmoid(-o) / m)[:, None])


class Adam:
    """beta1=0, beta2=0.99 as in the paper. lrmul: per-prefix lr multiplier (paper: 0.01 on the mapping net)."""
    def __init__(s, lr, b1=0.0, b2=0.99, eps=1e-8, lrmul=None):
        s.lr, s.b1, s.b2, s.eps, s.lrmul, s.t, s.m, s.v = lr, b1, b2, eps, lrmul or {}, 0, {}, {}

    def step(s, params):
        s.t += 1
        for name, p, g, k in params:
            gr = g[k]; m = s.m.setdefault(name, np.zeros_like(p)); v = s.v.setdefault(name, np.zeros_like(p))
            m *= s.b1; m += (1 - s.b1) * gr; v *= s.b2; v += (1 - s.b2) * gr * gr
            mult = next((x for pre, x in s.lrmul.items() if name.startswith(pre)), 1.0)
            p -= s.lr * mult * (m / (1 - s.b1 ** s.t)) / (np.sqrt(v / (1 - s.b2 ** s.t)) + s.eps)
