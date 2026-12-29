"""DDPM training objective and samplers (Algorithms 1 and 2), numpy."""
import numpy as onp
from xp import np, host


def schedule(T=1000, b0=1e-4, b1=0.02):
    beta = onp.linspace(b0, b1, T); alpha = 1 - beta; abar = onp.cumprod(alpha); return beta, alpha, abar


def loss_and_grads(net, x0, t, eps, abar):
    """L_simple = mean ||eps - eps_theta(sqrt(abar_t) x0 + sqrt(1-abar_t) eps, t)||^2, eq. (14). t is an int array (0-based index into abar)."""
    a = np.asarray(abar[onp.asarray(t)].reshape(-1, 1, 1, 1)); x0, eps = np.asarray(x0), np.asarray(eps); xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
    pred = net.forward(xt.astype(x0.dtype), np.asarray(t).astype(x0.dtype)); d = pred - eps; L = float((d ** 2).mean())
    net.backward((2 * d / d.size).astype(x0.dtype)); return L


def sample(net, n, shape, rng, T=1000, steps=None, dtype=np.float32):
    """Algorithm 2 with sigma_t^2 = beta_t. steps: optional subset of timesteps is NOT DDPM (see paper 31, DDIM); default full T."""
    beta, alpha, abar = schedule(T); x = np.asarray(rng.standard_normal((n,) + shape).astype(dtype))
    for t in range(T - 1, -1, -1):
        e = net.forward(x, np.full(n, t, dtype)); mean = (x - float(beta[t] / onp.sqrt(1 - abar[t])) * e) / float(onp.sqrt(alpha[t]))
        x = mean + (float(onp.sqrt(beta[t])) * np.asarray(rng.standard_normal(x.shape)) if t > 0 else 0)
        x = x.astype(dtype)
    return host(np.clip(x, -1, 1))
