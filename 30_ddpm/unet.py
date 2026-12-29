"""Small DDPM U-Net (Ho et al. 2020, App. B shape: ResBlocks with GroupNorm+SiLU, sinusoidal time embedding through an MLP, skip concat, nearest upsample), numpy, manual backward.
ponytail: no self-attention at 16x16 and no dropout (MNIST 32x32, 2 downsamplings); convs have no bias (GroupNorm follows, time-embedding projection adds a per-channel bias). Ceiling: add Attn for CIFAR10-size runs."""
import math
from xp import np
from layers import Conv, Linear


def sig(x): return 1 / (1 + np.exp(-x))


class SiLU:
    def __init__(s): s.p = {}; s.g = {}
    def forward(s, x, train=True): s.x = x; s.s = sig(x); return x * s.s
    def backward(s, dy): return dy * (s.s + s.x * s.s * (1 - s.s))


class GN:
    """GroupNorm over (C/G, H, W) per sample and group, learned per-channel gamma/beta."""
    def __init__(s, c, groups=8, dtype=np.float32, eps=1e-5):
        s.G, s.eps = groups, eps; s.p = {"gamma": np.ones(c, dtype), "beta": np.zeros(c, dtype)}; s.g = {}

    def forward(s, x, train=True):
        N, C, H, W = x.shape; xg = x.reshape(N, s.G, -1); mu = xg.mean(2, keepdims=True); var = xg.var(2, keepdims=True)
        s.inv = 1 / np.sqrt(var + s.eps); s.xh = ((xg - mu) * s.inv).reshape(N, C, H, W)
        return s.p["gamma"].reshape(1, -1, 1, 1) * s.xh + s.p["beta"].reshape(1, -1, 1, 1)

    def backward(s, dy):
        N, C, H, W = dy.shape; s.g["gamma"] = (dy * s.xh).sum((0, 2, 3)); s.g["beta"] = dy.sum((0, 2, 3))
        dxh = (dy * s.p["gamma"].reshape(1, -1, 1, 1)).reshape(N, s.G, -1); xh = s.xh.reshape(N, s.G, -1); m = dxh.shape[2]
        return (s.inv / m * (m * dxh - dxh.sum(2, keepdims=True) - xh * (dxh * xh).sum(2, keepdims=True))).reshape(N, C, H, W)


class Res:
    """GN-SiLU-Conv3 (+ time bias) -GN-SiLU-Conv3, plus skip (1x1 conv when channels change)."""
    def __init__(s, cin, cout, tdim, rng, dtype=np.float32):
        s.n1, s.a1, s.c1 = GN(cin, 8, dtype), SiLU(), Conv(cin, cout, 3, 1, 1, rng, 0.05, dtype)
        s.at, s.lt = SiLU(), Linear(tdim, cout, rng, 0.05, dtype)
        s.n2, s.a2, s.c2 = GN(cout, 8, dtype), SiLU(), Conv(cout, cout, 3, 1, 1, rng, 0.02, dtype)
        s.sk = None if cin == cout else Conv(cin, cout, 1, 1, 0, rng, 0.05, dtype)
        s.leaves = [s.n1, s.a1, s.c1, s.at, s.lt, s.n2, s.a2, s.c2] + ([s.sk] if s.sk else [])

    def forward(s, x, te):
        h = s.c1.forward(s.a1.forward(s.n1.forward(x))); h = h + s.lt.forward(s.at.forward(te))[:, :, None, None]
        h = s.c2.forward(s.a2.forward(s.n2.forward(h))); return h + (x if s.sk is None else s.sk.forward(x))

    def backward(s, dy):
        dh = s.n2.backward(s.a2.backward(s.c2.backward(dy)))
        dte = s.at.backward(s.lt.backward(dh.sum((2, 3))))
        dx = s.n1.backward(s.a1.backward(s.c1.backward(dh))); return dx + (dy if s.sk is None else s.sk.backward(dy)), dte


class Up2:
    def __init__(s): s.p = {}; s.g = {}
    def forward(s, x): return x.repeat(2, 2).repeat(2, 3)
    def backward(s, dy): N, C, H, W = dy.shape; return dy.reshape(N, C, H // 2, 2, W // 2, 2).sum((3, 5))


def temb(t, dim):
    f = np.exp(-math.log(10000) * np.arange(dim // 2) / (dim // 2)); a = t[:, None] * f[None]; return np.concatenate([np.sin(a), np.cos(a)], 1)


class UNet:
    def __init__(s, rng, ch=32, tdim=64, dtype=np.float32):
        s.ch, s.tdim, s.dt = ch, tdim, dtype; e = tdim * 2
        s.t1, s.ta, s.t2 = Linear(tdim, e, rng, 0.05, dtype), SiLU(), Linear(e, e, rng, 0.05, dtype)
        s.cin = Conv(1, ch, 3, 1, 1, rng, 0.05, dtype)
        s.r0 = Res(ch, ch, e, rng, dtype); s.d1 = Conv(ch, ch, 3, 2, 1, rng, 0.05, dtype)
        s.r1 = Res(ch, 2 * ch, e, rng, dtype); s.d2 = Conv(2 * ch, 2 * ch, 3, 2, 1, rng, 0.05, dtype)
        s.rm = Res(2 * ch, 2 * ch, e, rng, dtype)
        s.u1 = Up2(); s.r2 = Res(4 * ch, 2 * ch, e, rng, dtype); s.u0 = Up2(); s.r3 = Res(3 * ch, ch, e, rng, dtype)
        s.no, s.ao, s.co = GN(ch, 8, dtype), SiLU(), Conv(ch, 1, 3, 1, 1, rng, 0.02, dtype)
        s.mods = [s.t1, s.ta, s.t2, s.cin, s.r0, s.d1, s.r1, s.d2, s.rm, s.r2, s.r3, s.no, s.ao, s.co]
        for l in s.leaves(): l.p = {k: np.asarray(v) for k, v in l.p.items()}  # init uses the NumPy rng, then moves to the device

    def leaves(s):
        out = []
        for m in s.mods: out += m.leaves if isinstance(m, Res) else [m]
        return out

    def params(s):
        return [(f"{i}.{type(l).__name__}.{k}", v, l.g, k) for i, l in enumerate(s.leaves()) for k, v in l.p.items()]

    def forward(s, x, t):
        te = s.t2.forward(s.ta.forward(s.t1.forward(temb(np.asarray(t), s.tdim).astype(s.dt)))); s.h = h = s.cin.forward(np.asarray(x))
        s.s0 = h = s.r0.forward(h, te); h = s.d1.forward(h); s.s1 = h = s.r1.forward(h, te); h = s.d2.forward(h); h = s.rm.forward(h, te)
        h = np.concatenate([s.u1.forward(h), s.s1], 1); h = s.r2.forward(h, te); h = np.concatenate([s.u0.forward(h), s.s0], 1); h = s.r3.forward(h, te)
        return s.co.forward(s.ao.forward(s.no.forward(h)))

    def backward(s, dy):
        ch = s.ch; dte = 0; d = s.no.backward(s.ao.backward(s.co.backward(dy)))
        d, a = s.r3.backward(d); dte = dte + a; ds0 = d[:, 2 * ch:]; d = s.u0.backward(d[:, :2 * ch])
        d, a = s.r2.backward(d); dte = dte + a; ds1 = d[:, 2 * ch:]; d = s.u1.backward(d[:, :2 * ch])
        d, a = s.rm.backward(d); dte = dte + a; d = s.d2.backward(d) + ds1
        d, a = s.r1.backward(d); dte = dte + a; d = s.d1.backward(d) + ds0
        d, a = s.r0.backward(d); dte = dte + a; s.cin.backward(d)
        s.t1.backward(s.ta.backward(s.t2.backward(dte)))
