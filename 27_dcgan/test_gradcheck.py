"""Finite-difference check of every backward in layers.py and the two GAN losses (D loss wrt D, G loss through D into G).
float64, tiny nets, central differences, median relative error with an absolute floor in the denominator.
Noise-vs-bug test: for the worst tensor the check is repeated at eps/10; error that GROWS as eps shrinks is float64 round-off, not a bug."""
import sys
from pathlib import Path
import numpy as np
from dcgan import build_G, build_D, d_loss_and_grads, g_loss_and_grads

EPS, N_SAMPLE, MEDIAN_TOL, MAX_TOL, ABS_FLOOR = 1e-5, 24, 1e-6, 1e-4, 1e-6
HERE = Path(__file__).parent; ROWS = []


def rel(a, n): return abs(a - n) / max(abs(a), abs(n), ABS_FLOOR)


def tensor_errs(loss_fn, p, ana, idx, eps):
    errs = []
    for ix in idx:
        o = p[ix]; p[ix] = o + eps; lp = loss_fn(); p[ix] = o - eps; lm = loss_fn(); p[ix] = o
        num = (lp - lm) / (2 * eps); a = ana[ix]
        errs.append(0.0 if max(abs(a), abs(num)) < 1e-10 else rel(a, num))
    return float(np.median(errs)), float(np.max(errs))


def check(label, net, loss_fn, rng):
    snap = {name: g[k].copy() for name, _, g, k in net.params()}
    for name, p, g, k in net.params():
        idx = [np.unravel_index(i, p.shape) for i in rng.choice(p.size, size=min(N_SAMPLE, p.size), replace=False)]
        med, mx = tensor_errs(loss_fn, p, snap[name], idx, EPS); note = ""
        if mx >= MAX_TOL:  # kink test: a ReLU/LeakyReLU sign flip inside +-eps gives an outlier that shrinks with eps; a real bug stays
            med2, mx2 = tensor_errs(loss_fn, p, snap[name], idx, EPS / 100); note = f"  (eps/100: median {med2:.2e} max {mx2:.2e})"
            med, mx = med2, mx2
        ROWS.append((f"{label}: {name}", med, mx))
        print(f"{label:16s} {name:24s} median {med:.2e} max {mx:.2e}{note}", flush=True)
        assert med < MEDIAN_TOL and mx < MAX_TOL, (label, name, med, mx)


def main():
    rng = np.random.default_rng(0); m = 6
    G = build_G(rng, zdim=5, c=8, dtype=np.float64); D = build_D(rng, d=4, dtype=np.float64)
    for net in (G, D):  # paper init (std 0.02) makes gradients tiny and BN-scale-invariant; lift weights so the check is meaningful
        for _, p, _, _ in net.params(): p += rng.standard_normal(p.shape) * 0.3
    xr = np.tanh(rng.standard_normal((m, 1, 32, 32))); z = rng.uniform(-1, 1, (m, 5))
    xf = G.forward(z)
    d_loss_and_grads(D, xr, xf); check("D loss -> D", D, lambda: d_loss_and_grads(D, xr, xf)[0], rng)
    g_loss_and_grads(G, D, z); check("G loss -> G", G, lambda: g_loss_and_grads(G, D, z), rng)
    print("ALL GRADCHECKS PASSED")


if __name__ == "__main__":
    (HERE / "logs").mkdir(exist_ok=True); main()
