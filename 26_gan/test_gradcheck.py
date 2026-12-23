"""
Finite-difference check of both hand-written backward passes:
  (1) D loss wrt D parameters (real+fake batch, dropout masks frozen),
  (2) G loss wrt G parameters, backpropagated THROUGH D (frozen masks), for both the
      saturating (Algorithm 1) and non-saturating (Sec. 3) generator losses.
Small nets, float64, central differences. Dropout masks are frozen so the +eps/-eps
evaluations are the same deterministic function. Reports median AND max relative
error per parameter tensor; saves figures/gradcheck_summary.png and logs/gradcheck.log.
"""
import sys
from pathlib import Path
import numpy as np
import gan

EPS = 1e-6
N_SAMPLE = 24
MEDIAN_TOL = 1e-6
MAX_TOL = 1e-4
ABS_FLOOR = 1e-6  # float64 FD noise is ~1e-11 absolute, so entries with grads below ~1e-6 cannot be judged relatively
HERE = Path(__file__).parent
ROWS = []  # (label, median, max)


def rel(a, n):
    return abs(a - n) / max(abs(a), abs(n), ABS_FLOOR)


def check(label, net, loss_fn, rng):
    """loss_fn() -> scalar loss, and must have already been run once with backward so net.g is filled."""
    # snapshot ALL analytic grads first: loss_fn() re-runs backward and overwrites net.g
    snap = {name: g[k].copy() for name, _, g, k in net.params()}
    for name, p, g, k in net.params():
        ana_all = snap[name]
        idx = [np.unravel_index(i, p.shape)
               for i in rng.choice(p.size, size=min(N_SAMPLE, p.size), replace=False)]
        errs = []
        for ix in idx:
            o = p[ix]
            p[ix] = o + EPS; lp = loss_fn()
            p[ix] = o - EPS; lm = loss_fn()
            p[ix] = o
            num = (lp - lm) / (2 * EPS)
            e = rel(ana_all[ix], num)
            # an entry whose analytic AND numeric grads are both ~0 is a dead unit, not an error
            errs.append(0.0 if max(abs(ana_all[ix]), abs(num)) < 1e-10 else e)
        med, mx = float(np.median(errs)), float(np.max(errs))
        ROWS.append((f"{label}: {name}", med, mx))
        print(f"{label:22s} {name:22s} median {med:.2e}  max {mx:.2e}")
        assert med < MEDIAN_TOL and mx < MAX_TOL, (label, name, med, mx)


def main():
    rng = np.random.default_rng(0)
    m, zdim = 8, 6
    G = gan.build_G(rng, zdim=zdim, hidden=(10, 12), out=15)
    D = gan.build_D(rng, in_dim=15, units=(7, 5), k=3)
    D.set_freeze(True)
    xr = rng.random((m, 15))
    z = gan.sample_z(rng, m, zdim)

    # (1) D loss wrt D params
    xf = G.forward(z)
    gan.d_loss_and_grads(D, xr, xf)  # draws the masks that stay frozen from here on
    check("D loss -> D params", D, lambda: gan.d_loss_and_grads(D, xr, xf)[0], rng)

    # (2) G loss through D into G, both variants
    for mode in ("nonsat", "minimax"):
        D.set_freeze(False)
        gan.g_loss_and_grads(G, D, z, mode)
        D.set_freeze(True)  # keep the mask drawn by the call above
        gan.g_loss_and_grads(G, D, z, mode)
        check(f"G loss[{mode}] -> G", G, lambda: gan.g_loss_and_grads(G, D, z, mode)[0], rng)
        # backward must not have changed the loss: re-run analytic once more for a clean fill
    print("ALL GRADCHECKS PASSED")
    save_fig()


def save_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(ROWS) + 1.2))
    y = np.arange(len(ROWS))
    ax.barh(y - 0.2, [max(r[1], 1e-13) for r in ROWS], 0.4, color="#0ca30c", label="median rel. err")
    ax.barh(y + 0.2, [max(r[2], 1e-13) for r in ROWS], 0.4, color="#4c78a8", label="max rel. err")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in ROWS], fontsize=7); ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(MEDIAN_TOL, color="#0ca30c", ls="--", lw=1); ax.axvline(MAX_TOL, color="#4c78a8", ls="--", lw=1)
    ax.set_xlabel("relative error vs central finite difference (log); dashed = tolerances")
    ax.set_title("26_gan gradcheck: D path and G-through-D path")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "gradcheck_summary.png", dpi=150)
    print("saved figures/gradcheck_summary.png")


if __name__ == "__main__":
    (HERE / "logs").mkdir(exist_ok=True)
    main()
