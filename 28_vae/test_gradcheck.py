"""
Numerical gradient check of the hand-written VAE backward pass.

The sampling noise eps is drawn ONCE and held fixed through every finite
difference: the loss is then a deterministic function of the parameters, and the
reparameterisation path (dL/dz flowing into mu and log sigma^2) is checked
exactly. Redrawing eps inside the difference would measure noise, not gradient.

Gate = MEDIAN relative error per tensor (house rule from 10_unet), worst case
reported and plotted but not gated. Also checks the KL term against its
closed form integral (Monte Carlo), and the z-gradient used by HMC.
Figure: figures/gradcheck_summary.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vae import VAE

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
EPS, MEDIAN_TOL, WORST_TOL, N_SAMPLES = 1e-6, 1e-6, 1e-4, 25
C_OK, C_WARN, C_BAD = "#2E7D32", "#ED6C02", "#C62828"


def rel_err(a, b):
    return abs(a - b) / max(1e-12, abs(a) + abs(b))


def check(name, f, p, g, rng, results):
    errs = []
    for fi in rng.choice(p.size, size=min(N_SAMPLES, p.size), replace=False):
        idx = np.unravel_index(fi, p.shape)
        o = p[idx]
        p[idx] = o + EPS
        a = f()
        p[idx] = o - EPS
        b = f()
        p[idx] = o
        errs.append(rel_err((a - b) / (2 * EPS), g[idx]))
    med, worst = float(np.median(errs)), float(np.max(errs))
    st = "PASS" if med < MEDIAN_TOL else "FAIL"
    results.append((name, med, worst, st))
    print(f"  {name:<18} median {med:.3e}   worst {worst:.3e}   {st}")
    return st == "PASS"


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    rng = np.random.default_rng(0)
    results, ok = [], True

    # small but structurally identical; init_sd large so every path is live
    m = VAE(n_in=24, n_hidden=16, n_z=5, init_sd=0.3, seed=1)
    x = rng.uniform(size=(7, 24))            # gray-valued targets in [0,1], like MNIST
    eps = rng.normal(size=(7, 5))            # FIXED through all differences
    wd = 1e-2

    m.loss(x, eps, wd)
    grads = {k: v.copy() for k, v in m.backward(wd).items()}
    print(f"VAE n_params={m.n_params()}  loss={m.loss(x, eps, wd):.5f}")
    for k in sorted(m.p):
        ok &= check(k, lambda: m.loss(x, eps, wd), m.p[k], grads[k], rng, results)

    # KL: closed form vs Monte Carlo of E_q[log q - log p]
    mu, lv = rng.normal(size=4), rng.normal(size=4) * 0.5
    sig = np.exp(0.5 * lv)
    z = mu + sig * rng.normal(size=(2_000_000, 4))
    logq = (-0.5 * ((z - mu) / sig) ** 2 - 0.5 * np.log(2 * np.pi) - np.log(sig)).sum(1)
    logp = (-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)).sum(1)
    mc = float((logq - logp).mean())
    cf = float((-0.5 * (1 + lv - mu ** 2 - np.exp(lv))).sum())
    print(f"\nKL closed form {cf:.5f}  vs Monte Carlo (2M samples) {mc:.5f}")
    ok &= abs(cf - mc) < 5e-3

    # z-gradient of log joint (used by the HMC marginal-likelihood estimator)
    zz = rng.normal(size=(3, 5))
    xx = x[:3]
    gz = m.grad_log_joint_z(xx, zz)
    errs = []
    for i in range(3):
        for j in range(5):
            zp, zm = zz.copy(), zz.copy()
            zp[i, j] += EPS
            zm[i, j] -= EPS
            num = (m.log_joint(xx, zp)[i] - m.log_joint(xx, zm)[i]) / (2 * EPS)
            errs.append(rel_err(num, gz[i, j]))
    med, worst = float(np.median(errs)), float(max(errs))
    st = "PASS" if med < MEDIAN_TOL else "FAIL"
    results.append(("grad_z log joint", med, worst, st))
    print(f"  grad_z log joint   median {med:.3e}   worst {worst:.3e}   {st}")
    ok &= st == "PASS"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [r[0] for r in results]
    med = np.array([r[1] for r in results])
    worst = np.array([r[2] for r in results])
    cols = [C_OK if a < MEDIAN_TOL and w < WORST_TOL else C_WARN if a < MEDIAN_TOL else C_BAD
            for a, w in zip(med, worst)]
    y = np.arange(len(names))
    ax.barh(y, np.maximum(med, 1e-18), color=cols, height=0.7, label="median")
    ax.scatter(np.maximum(worst, 1e-18), y, s=14, color="#37474F", zorder=3, label="worst entry")
    ax.axvline(MEDIAN_TOL, color="#C62828", ls="--", lw=1, label="gate 1e-6")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("relative error vs central difference (eps fixed)")
    ax.set_title(f"VAE gradcheck: {'ALL PASS' if ok else 'FAILURES'}; "
                 f"KL closed form {cf:.4f} vs MC {mc:.4f}", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "gradcheck_summary.png"), dpi=140)
    print("\n" + ("ALL GRADCHECKS PASS" if ok else "GRADCHECK FAILURES PRESENT"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
