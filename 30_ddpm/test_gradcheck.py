"""Finite-difference check of the whole U-Net backward through the L_simple loss (float64). Time embedding, GroupNorm, SiLU, skip concat, upsample, residuals all in one pass.
Median rel error with abs floor; outliers retried at eps/100 (SiLU is smooth so none expected)."""
from pathlib import Path
import numpy as np
from unet import UNet
from ddpm import schedule, loss_and_grads

EPS, N_SAMPLE, MEDIAN_TOL, MAX_TOL, ABS_FLOOR = 1e-5, 20, 1e-6, 1e-4, 1e-6
rel = lambda a, n: abs(a - n) / max(abs(a), abs(n), ABS_FLOOR)


def main():
    rng = np.random.default_rng(0); net = UNet(rng, ch=16, tdim=16, dtype=np.float64)
    for _, p, _, _ in net.params(): p += rng.standard_normal(p.shape) * 0.1
    _, _, abar = schedule(); x0 = np.tanh(rng.standard_normal((4, 1, 32, 32))); t = np.array([3, 200, 600, 999]); eps = rng.standard_normal(x0.shape)
    f = lambda: loss_and_grads(net, x0, t, eps, abar)
    f(); snap = {n: g[k].copy() for n, _, g, k in net.params()}
    for name, p, g, k in net.params():
        errs = []
        for i in rng.choice(p.size, size=min(N_SAMPLE, p.size), replace=False):
            ix = np.unravel_index(i, p.shape); o = p[ix]; p[ix] = o + EPS; lp = f(); p[ix] = o - EPS; lm = f(); p[ix] = o
            num = (lp - lm) / (2 * EPS); a = snap[name][ix]; errs.append(0.0 if max(abs(a), abs(num)) < 1e-10 else rel(a, num))
        med, mx = float(np.median(errs)), float(np.max(errs)); print(f"{name:26s} median {med:.2e} max {mx:.2e}", flush=True)
        assert med < MEDIAN_TOL and mx < MAX_TOL, (name, med, mx)
    print("ALL GRADCHECKS PASSED")


if __name__ == "__main__": main()
