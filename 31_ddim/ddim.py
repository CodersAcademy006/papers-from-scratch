"""DDIM (Song, Meng, Ermon 2020, arXiv:2010.02502) on top of the paper-30 DDPM U-Net, numpy.
Same trained eps-model; only the sampler changes. abar here is the paper's alpha_t (cumulative product), alpha_0 := 1."""
import sys
from pathlib import Path
import numpy as np
for p in (Path(__file__).resolve().parent.parent / "30_ddpm", Path(__file__).resolve().parent):  # repo layout, or flat Kaggle dir
    if p.is_dir(): sys.path.insert(0, str(p))
from unet import UNet
from xp import np as xp, host
from ddpm import schedule


def load_net(path, ch=32):
    net = UNet(np.random.default_rng(0), ch=ch); z = np.load(path)
    for n, p, _, _ in net.params(): p[...] = xp.asarray(z[n])
    return net


def tau_seq(S, T=1000, kind="linear"):
    """Appendix D.2: tau_i = floor(c i) (linear) or floor(c i^2) (quadratic), i=1..S, c so tau_S ~ T. Returned 0-based (t-1), increasing."""
    i = np.arange(1, S + 1)
    t = np.floor(i * T / S) if kind == "linear" else np.floor(i ** 2 * T / S ** 2)
    return np.unique(np.clip(t.astype(int), 1, T)) - 1


def sigma(abar_t, abar_prev, eta):
    """sigma_t = eta sqrt((1-abar_prev)/(1-abar_t)) sqrt(1-abar_t/abar_prev); eta=1 on the full sequence is the DDPM posterior std."""
    return eta * np.sqrt((1 - abar_prev) / (1 - abar_t)) * np.sqrt(1 - abar_t / abar_prev)


def step(x, eps, abar_t, abar_prev, eta, rng=None):
    """Eq. (12): x_prev = sqrt(abar_prev) x0_pred + sqrt(1-abar_prev-sigma^2) eps + sigma z."""
    abar_t, abar_prev = float(abar_t), float(abar_prev)
    hat = eta == "hat"  # sigma-hat: the eta=1 (posterior) mean with the larger noise sqrt(1 - abar_t/abar_prev), none on the last step
    s = float(sigma(abar_t, abar_prev, 1.0 if hat else eta))
    x0p = (x - np.sqrt(1 - abar_t).item() * eps) / np.sqrt(abar_t).item()
    out = np.sqrt(abar_prev).item() * x0p + np.sqrt(max(1 - abar_prev - s ** 2, 0)).item() * eps
    if hat: s = float(np.sqrt(1 - abar_t / abar_prev)) if abar_prev < 1 else 0.0
    if s > 0: out = out + s * xp.asarray(rng.standard_normal(x.shape))
    return out.astype(x.dtype)


def sample(net, xT, S, eta, rng=None, T=1000, kind="linear", clip=True, deadline=None):
    """Generate from xT (n,1,32,32) with S steps. eta=0 is DDIM (no rng use), eta=1 is DDPM-style ancestral sampling over the same sub-sequence."""
    _, _, abar = schedule(T); tau = tau_seq(S, T, kind); x = xp.asarray(xT); n = len(x)
    for i in range(len(tau) - 1, -1, -1):
        if deadline and __import__("time").time() > deadline: return None
        t = tau[i]; ap = abar[tau[i - 1]] if i > 0 else 1.0
        x = step(x, net.forward(x, np.full(n, t, np.float32)), abar[t], ap, eta, rng)
    return host(xp.clip(x, -1, 1) if clip else x)


def encode(net, x0, S, T=1000, kind="linear"):
    """Reverse of the eta=0 ODE (paper Sec. 5.2 / eq. 14): x0 -> xT by running the same update toward higher noise, eps taken at the current (lower-noise) level."""
    _, _, abar = schedule(T); tau = tau_seq(S, T, kind); x = xp.asarray(x0); n = len(x)
    cur_t, cur_ab = 0, 1.0  # level 0: abar=1; model queried at timestep index 0 (approximation, see JOURNAL)
    for t in tau:
        eps = net.forward(x, np.full(n, cur_t, np.float32)); x0p = (x - float(np.sqrt(1 - cur_ab)) * eps) / float(np.sqrt(cur_ab))
        x = (float(np.sqrt(abar[t])) * x0p + float(np.sqrt(1 - abar[t])) * eps).astype(x0.dtype); cur_t, cur_ab = t, abar[t]
    return host(x)


def slerp(z0, z1, a):
    """Spherical linear interpolation (Shoemake 1985), per sample, flattened vectors."""
    a0, a1 = z0.reshape(len(z0), -1), z1.reshape(len(z1), -1)
    th = np.arccos(np.clip((a0 * a1).sum(1) / (np.linalg.norm(a0, axis=1) * np.linalg.norm(a1, axis=1)), -1, 1))[:, None]
    out = (np.sin((1 - a) * th) * a0 + np.sin(a * th) * a1) / np.sin(th); return out.reshape(z0.shape).astype(z0.dtype)
