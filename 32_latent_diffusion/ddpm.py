"""DDPM objective, ancestral sampler and Adam+EMA, numpy (same maths as 30_ddpm; T and the beta range are arguments here)."""
import numpy as np


def schedule(T=1000, b0=1e-4, b1=0.02):
    beta = np.linspace(b0, b1, T); assert beta.max() < 0.5, 'beta range too large for this T (use T >= 100)'; alpha = 1 - beta; abar = np.cumprod(alpha); return beta, alpha, abar


def loss_and_grads(net, x0, t, eps, abar):
    """L_simple = mean ||eps - eps_theta(sqrt(abar_t) x0 + sqrt(1-abar_t) eps, t)||^2. t is an int array (0-based index into abar)."""
    a = abar[t].reshape(-1, 1, 1, 1); xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
    pred = net.forward(xt.astype(x0.dtype), t.astype(x0.dtype)); d = pred - eps; L = float((d ** 2).mean())
    net.backward((2 * d / d.size).astype(x0.dtype)); return L


def sample(net, n, shape, rng, sched, clip=True, dtype=np.float32):
    """Algorithm 2, sigma_t^2 = beta_t. sched = schedule(T,...) tuple. clip=False for latents (they are not bounded to [-1,1])."""
    beta, alpha, abar = sched; T = len(beta); x = rng.standard_normal((n,) + shape).astype(dtype)
    for t in range(T - 1, -1, -1):
        e = net.forward(x, np.full(n, t, dtype)); mean = (x - beta[t] / np.sqrt(1 - abar[t]) * e) / np.sqrt(alpha[t])
        x = (mean + (np.sqrt(beta[t]) * rng.standard_normal(x.shape) if t > 0 else 0)).astype(dtype)
    return np.clip(x, -1, 1) if clip else x


class Adam:
    """Adam with optional EMA of the weights. params = net.params() list of (name, array, grad dict, key)."""
    def __init__(s, params, lr, ema=None, b1=0.9, b2=0.999):
        s.P, s.lr, s.b1, s.b2, s.t, s.decay = params, lr, b1, b2, 0, ema
        s.m = [np.zeros_like(p) for _, p, _, _ in params]; s.v = [np.zeros_like(p) for _, p, _, _ in params]
        s.ema = [p.copy() for _, p, _, _ in params] if ema is not None else None

    def step(s, lr=None):
        s.t += 1; lr = s.lr if lr is None else lr; gn = 0.0
        for i, (_, p, g, k) in enumerate(s.P):
            gr = g[k]; gn += float((gr ** 2).sum()); s.m[i] = s.b1 * s.m[i] + (1 - s.b1) * gr; s.v[i] = s.b2 * s.v[i] + (1 - s.b2) * gr ** 2
            p -= lr * (s.m[i] / (1 - s.b1 ** s.t)) / (np.sqrt(s.v[i] / (1 - s.b2 ** s.t)) + 1e-8)
            if s.ema is not None: s.ema[i] = s.decay * s.ema[i] + (1 - s.decay) * p
        return gn ** 0.5

    def swap_ema(s):
        """Exchange live weights and EMA weights in place (call twice to restore)."""
        for (_, p, _, _), e in zip(s.P, s.ema): tmp = p.copy(); p[...] = e; e[...] = tmp
