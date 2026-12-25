"""DCGAN (Radford et al. 2015) for 32x32 single-channel images, numpy only. Architecture follows the guidelines list in Sec 3:
strided conv in D, fractional-strided conv in G, batchnorm everywhere except G output and D input, ReLU in G (Tanh out), LeakyReLU(0.2) in D, no pooling,
no hidden FC layers except the input projection of G and the final sigmoid unit of D. Weights N(0, 0.02). Adam lr 2e-4, beta1 0.5."""
import numpy as np
from layers import Conv, ConvT, Linear, BN, Act, Reshape, Seq


def build_G(rng, zdim=100, c=128, dtype=np.float32):
    return Seq([Linear(zdim, c * 16, rng, dtype=dtype), Reshape((c, 4, 4)), BN(c, dtype), Act("relu"),
                ConvT(c, c // 2, 4, 2, 1, rng, dtype=dtype), BN(c // 2, dtype), Act("relu"),
                ConvT(c // 2, c // 4, 4, 2, 1, rng, dtype=dtype), BN(c // 4, dtype), Act("relu"),
                ConvT(c // 4, 1, 4, 2, 1, rng, dtype=dtype), Act("tanh")])


def build_D(rng, d=64, dtype=np.float32):
    return Seq([Conv(1, d, 4, 2, 1, rng, dtype=dtype), Act("lrelu"),
                Conv(d, 2 * d, 4, 2, 1, rng, dtype=dtype), BN(2 * d, dtype), Act("lrelu"),
                Conv(2 * d, 4 * d, 4, 2, 1, rng, dtype=dtype), BN(4 * d, dtype), Act("lrelu"),
                Reshape((4 * d * 16,)), Linear(4 * d * 16, 1, rng, dtype=dtype)])


def sig(x): return 1 / (1 + np.exp(-x))
def softplus(x): return np.logaddexp(0, x)


def d_loss_and_grads(D, xr, xf):
    """-log D(x) - log(1 - D(G(z))), mean over batch. Real and fake go through D as separate batches (separate BN stats). Grads accumulate into D.layers[*].g."""
    lr_ = D.forward(xr); Lr = softplus(-lr_).mean(); D.backward(-sig(-lr_) / len(xr))
    acc = {id(l): {k: g.copy() for k, g in l.g.items()} for l in D.layers}
    lf = D.forward(xf); Lf = softplus(lf).mean(); D.backward(sig(lf) / len(xf))
    for l in D.layers:
        for k in l.g: l.g[k] = l.g[k] + acc[id(l)][k]
    return float(Lr + Lf), float(sig(lr_).mean()), float(sig(lf).mean())


def g_loss_and_grads(G, D, z):
    """non-saturating loss -log D(G(z)); grads flow through D (D's own grads are overwritten and must be ignored) into G."""
    x = G.forward(z); l = D.forward(x); L = softplus(-l).mean()
    G.backward(D.backward(-sig(-l) / len(z))); return float(L)


class Adam:
    def __init__(s, net, lr=2e-4, b1=0.5, b2=0.999, eps=1e-8):
        s.net, s.lr, s.b1, s.b2, s.eps, s.t = net, lr, b1, b2, eps, 0
        s.m = [np.zeros_like(p) for _, p, _, _ in net.params()]; s.v = [np.zeros_like(p) for _, p, _, _ in net.params()]

    def step(s):
        s.t += 1
        for i, (_, p, g, k) in enumerate(s.net.params()):
            s.m[i] = s.b1 * s.m[i] + (1 - s.b1) * g[k]; s.v[i] = s.b2 * s.v[i] + (1 - s.b2) * g[k] ** 2
            p -= s.lr * (s.m[i] / (1 - s.b1 ** s.t)) / (np.sqrt(s.v[i] / (1 - s.b2 ** s.t)) + s.eps)
