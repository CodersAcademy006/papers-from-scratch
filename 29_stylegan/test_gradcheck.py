"""Finite-difference check of every backward in layers.py / stylegan.py: D loss -> D, and G loss -> through D -> G including the
style-mixing path, the AdaIN/noise/const/A layers and the mapping net. float64, tiny nets, central differences, median relative
error per tensor with an absolute floor. Noise inputs are drawn once and held fixed (otherwise the loss is not a function of the weights).
Extras: eps sweep (correct gradient = V/U shape: truncation error falls, then float round-off rises; a bug stays flat) and
3 negative controls that inject a known bug and MUST be caught. Writes figures/gradcheck_summary.png."""
import warnings, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import layers, stylegan
from stylegan import Generator, Discriminator, d_loss_and_grads, g_loss_dx

warnings.filterwarnings("ignore", category=RuntimeWarning)
EPS, N_SAMPLE, MEDIAN_TOL, MAX_TOL, ABS_FLOOR = 1e-5, 20, 1e-6, 1e-4, 1e-6
HERE = Path(__file__).parent


def rel(a, n): return abs(a - n) / max(abs(a), abs(n), ABS_FLOOR)


def tensor_errs(loss_fn, p, ana, idx, eps):
    errs = []
    for ix in idx:
        o = p[ix]; p[ix] = o + eps; lp = loss_fn(); p[ix] = o - eps; lm = loss_fn(); p[ix] = o
        num = (lp - lm) / (2 * eps); a = ana[ix]
        errs.append(0.0 if max(abs(a), abs(num)) < 1e-10 else rel(a, num))
    return float(np.median(errs)), float(np.max(errs))


def check(label, params, loss_fn, rng, rows, verbose=True):
    """params: list of (name,p,g,k) whose grads are already filled. Returns True if all tensors pass."""
    snap = {name: g[k].copy() for name, _, g, k in params}; ok = True
    for name, p, g, k in params:
        idx = [np.unravel_index(i, p.shape) for i in rng.choice(p.size, size=min(N_SAMPLE, p.size), replace=False)]
        med, mx = tensor_errs(loss_fn, p, snap[name], idx, EPS); note = ""
        if mx >= MAX_TOL:  # LeakyReLU kink: a sign flip inside +-eps gives an outlier that shrinks with eps; a real bug does not
            med, mx = tensor_errs(loss_fn, p, snap[name], idx, EPS / 100); note = " (retry eps/100)"
        rows.append((f"{label}: {name}", med, mx)); good = med < MEDIAN_TOL and mx < MAX_TOL; ok &= good
        if verbose or not good: print(f"{label:10s} {name:24s} median {med:.2e} max {mx:.2e}{note}{'' if good else '  FAIL'}", flush=True)
    return ok


def setup(seed=0):
    rng = np.random.default_rng(seed)
    G = Generator(rng, zdim=5, dw=5, n_map=2, ch=(4, 4, 3), dtype=np.float64); D = Discriminator(rng, c=(3, 4, 4), dtype=np.float64)
    for _, p, _, _ in G.params() + D.params("D."): p += rng.standard_normal(p.shape) * 0.2   # lift so every path (noise B=0, ...) is live
    m = 4; xr = np.tanh(rng.standard_normal((m, 1, 16, 16))); z, z2 = rng.standard_normal((m, 5)), rng.standard_normal((m, 5))
    noise = [rng.standard_normal((m, 1, hw, hw)) for hw in (4, 4, 8, 8, 16, 16)]
    return rng, G, D, xr, z, z2, noise


def run_checks(rng, G, D, xr, z, z2, noise, rows, verbose=True):
    cross = 3
    xf = G.forward(z, z2, cross, noise)
    d_loss_and_grads(D, xr, xf); ok = check("D loss", D.params("D."), lambda: d_loss_and_grads(D, xr, xf)[0], rng, rows, verbose)
    lg, dx = g_loss_dx(D, xf); G.backward(dx)
    f = lambda: g_loss_dx(D, G.forward(z, z2, cross, noise))[0]
    ok &= check("G loss", G.params(), f, rng, rows, verbose)
    return ok


def eps_sweep(rng, G, D, xr, z, z2, noise):
    """Error vs eps for one tensor from each module type."""
    xf = G.forward(z, z2, 3, noise); lg, dx = g_loss_dx(D, xf); G.backward(dx)
    f = lambda: g_loss_dx(D, G.forward(z, z2, 3, noise))[0]
    want = ["map.0.W", "A.2.W", "syn.0.const.c", "syn.3.noise.B", "syn.4.adain" if False else "syn.5.conv.W", "syn.20.conv.W"]
    names = [n for n, *_ in G.params()]; want = [n for n in want if n in names]
    epss = 10.0 ** np.arange(-1, -11, -1.0); out = {}
    for name, p, g, k in G.params():
        if name not in want: continue
        idx = [np.unravel_index(i, p.shape) for i in rng.choice(p.size, size=min(12, p.size), replace=False)]
        ana = g[k].copy(); out[name] = [tensor_errs(f, p, ana, idx, e)[0] for e in epss]
    return epss, out


def negative_controls(rng_seed=1):
    """Each injects a known backward bug; the check MUST fail."""
    res = []
    def adain_bug(s_, dy):   # drops the mean(dxn*xn) term of the instance-norm backward
        s_.dstyle = np.concatenate([(dy * s_.xn).sum((2, 3)), dy.sum((2, 3))], 1); dxn = dy * s_.ys
        return s_.inv * (dxn - dxn.mean((2, 3), keepdims=True))
    def noise_bug(s_, dy): s_.g["B"] = 0.5 * (dy * s_.n).sum((0, 2, 3)); return dy
    def route_bug(s_, dws):   # mixing: send layer 3's gradient to the wrong source batch
        d = np.zeros((2 * s_._m, dws[0].shape[1]), dws[0].dtype)
        for k, dk in enumerate(dws):
            if k < s_._cross + 1: d[:s_._m] += dk
            else: d[s_._m:] += dk
        return d
    for name, cls, attr, bug in [("AdaIN backward drops mean(dxn*xn) term", layers.AdaIN, "backward", adain_bug),
                                 ("NoiseAdd grad scaled by 0.5", layers.NoiseAdd, "backward", noise_bug),
                                 ("mixing gradient routed past crossover", stylegan.Generator, "route", route_bug)]:
        orig = getattr(cls, attr); setattr(cls, attr, bug)
        try:
            rng, G, D, xr, z, z2, noise = setup(); rows = []
            caught = not run_checks(rng, G, D, xr, z, z2, noise, rows, verbose=False)
        finally: setattr(cls, attr, orig)
        worst = max(r[1] for r in rows); res.append((name, caught, worst)); print(f"NEGATIVE CONTROL '{name}': {'CAUGHT' if caught else 'MISSED'} (worst median {worst:.2e})", flush=True)
    return res


def main():
    rng, G, D, xr, z, z2, noise = setup(); rows = []
    ok = run_checks(rng, G, D, xr, z, z2, noise, rows)
    print(f"n_params G {sum(p.size for _, p, _, _ in G.params())} D {sum(p.size for _, p, _, _ in D.params())}")
    epss, sw = eps_sweep(rng, G, D, xr, z, z2, noise)
    print("eps sweep (median rel err):"); [print(f"  {n}: " + " ".join(f"{e:.0e}:{v:.1e}" for e, v in zip(epss, vs))) for n, vs in sw.items()]
    neg = negative_controls(); ok &= all(c for _, c, _ in neg)
    fig, ax = plt.subplots(1, 3, figsize=(17, 6))
    names = [r[0] for r in rows]; med = np.array([r[1] for r in rows]); mx = np.array([r[2] for r in rows]); y = np.arange(len(rows))
    ax[0].barh(y, np.maximum(med, 1e-18), color="#2E7D32", height=.7, label="median"); ax[0].scatter(np.maximum(mx, 1e-18), y, s=8, c="k", label="worst entry")
    ax[0].axvline(MEDIAN_TOL, c="r", ls="--", lw=1, label="gate 1e-6"); ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=5); ax[0].invert_yaxis()
    ax[0].set_xscale("log"); ax[0].legend(fontsize=7); ax[0].set_title("every tensor, float64, eps 1e-5", fontsize=9)
    for n, vs in sw.items(): ax[1].loglog(epss, np.maximum(vs, 1e-16), "o-", label=n, ms=3)
    ax[1].set(xlabel="eps", ylabel="median rel err", title="eps sweep: V shape = correct gradient"); ax[1].legend(fontsize=6); ax[1].invert_xaxis()
    ax[2].barh(range(len(neg)), [max(w, 1e-18) for *_, w in neg], color=["#2E7D32" if c else "#C62828" for _, c, _ in neg]); ax[2].set_xscale("log")
    ax[2].axvline(MEDIAN_TOL, c="r", ls="--"); ax[2].set_yticks(range(len(neg))); ax[2].set_yticklabels([n for n, *_ in neg], fontsize=6)
    ax[2].set_title("negative controls (green = bug caught)", fontsize=9)
    fig.suptitle(f"StyleGAN gradcheck: {'ALL PASS' if ok else 'FAILURES'}"); fig.tight_layout(); (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/gradcheck_summary.png", dpi=130)
    print("ALL GRADCHECKS PASSED" if ok else "GRADCHECK FAILURES"); return 0 if ok else 1


if __name__ == "__main__": sys.exit(main())
