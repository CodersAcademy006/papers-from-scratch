"""float64 gradient check of NT-Xent and of the whole encoder + head (conv, BN, ReLU, GAP, Linear), on real CIFAR-10 images.
Writes logs/gradcheck.json, logs/gradcheck.log, figures/gradcheck_summary.png. Exit code 1 if any real check fails or a negative control does not fail."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclr as S
from layers import BN
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{HERE}/logs", exist_ok=True); os.makedirs(f"{HERE}/figures", exist_ok=True)
LOG = open(f"{HERE}/logs/gradcheck.log", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

EPS = [1e-4, 1e-5, 1e-6]; TOL = 1e-6
rel = lambda a, n: abs(a - n) / max(abs(a) + abs(n), 1e-8)


def make_batch(n, size=16, seed=0):
    """n real CIFAR images, two augmented views each, cropped to size x size to keep the check cheap (float64)."""
    xtr = S.load_cifar()[0]; rng = np.random.default_rng(seed); xb = xtr[rng.choice(len(xtr), n, replace=False)]
    v = np.concatenate([S.augment(xb, rng, "crop_color"), S.augment(xb, rng, "crop_color")]).astype(np.float64)
    return v[:, :, :size, :size]


def check_entries(f, params, rng, per=6, eps_list=EPS):
    """params: list of (name, array, gradict, key). f() recomputes loss and fills the grads. Returns {name: [rel err per entry, best eps]}."""
    f(); out = {}
    for name, p, gd, k in params:
        g = gd[k].copy(); errs = []
        for j in rng.choice(p.size, min(per, p.size), replace=False):
            ix = np.unravel_index(j, p.shape); old = p[ix]; best = 1e9
            for e in eps_list:
                p[ix] = old + e; lp = f(grad=False); p[ix] = old - e; lm = f(grad=False); p[ix] = old
                best = min(best, rel(g[ix], (lp - lm) / (2 * e)))   # best over eps: a ReLU kink can straddle one eps; a real bug stays large at all of them
            errs.append(best)
        out[name] = errs
    return out


def make_model(head, widths=(4, 6, 6), zdim=5):
    m = S.SimCLR(np.random.default_rng(1), widths, head, zdim, np.float64)
    for _, p, _, _ in m.params():       # non-trivial BN scale/shift and linear bias: real values for gamma/beta/b, and no dead ReLU rows in the tiny net
        if p.ndim == 1: p += np.random.default_rng(2).standard_normal(p.shape) * 0.1
    return m


def model_check(head, tau, label, rng, widths=(4, 6, 6), zdim=5):
    x = make_batch(4)
    m = make_model(head, widths, zdim)
    def f(grad=True):
        h, z = m.forward(x, True); l, dz = S.ntxent(z, tau)
        if grad: m.backward(dz)
        return l
    res = check_entries(f, m.params(), rng); allerr = np.array([e for v in res.values() for e in v])
    P(f"[{label}] head={head} tau={tau}: {len(allerr)} entries over {len(res)} tensors, median rel err {np.median(allerr):.2e}, max {allerr.max():.2e}, pass={allerr.max() < TOL}")
    for k, v in res.items(): P(f"    {k:28s} max {max(v):.2e}")
    return res, bool(allerr.max() < TOL)


def loss_check(tau, rng):
    z = rng.standard_normal((10, 7)); l, dz = S.ntxent(z, tau); errs = []
    for ix in np.ndindex(*z.shape):
        best = 1e9
        for e in EPS:
            z[ix] += e; lp = S.ntxent(z, tau)[0]; z[ix] -= 2 * e; lm = S.ntxent(z, tau)[0]; z[ix] += e; best = min(best, rel(dz[ix], (lp - lm) / (2 * e)))
        errs.append(best)
    P(f"[ntxent alone] tau={tau}: {len(errs)} entries, median {np.median(errs):.2e}, max {max(errs):.2e}, pass={max(errs) < TOL}")
    return max(errs) < TOL, errs


def eps_sweep(fn_patch=None, n=12):
    """Median relative error of the encoder's first conv weights for eps = 1e-1 ... 1e-10, with an optional broken backward patched in."""
    rng = np.random.default_rng(5); x = make_batch(4); m = make_model("mlp")
    restore = fn_patch() if fn_patch else None
    def f(grad=True):
        h, z = m.forward(x, True); l, dz = S.ntxent(z, 0.5)
        if grad: m.backward(dz)
        return l
    f(); name, p, gd, k = m.params()[0]; g = gd[k].copy(); ids = rng.choice(p.size, n, replace=False); out = {}
    for e in [10.0 ** -i for i in range(1, 11)]:
        errs = []
        for j in ids:
            ix = np.unravel_index(j, p.shape); old = p[ix]; p[ix] = old + e; lp = f(grad=False); p[ix] = old - e; lm = f(grad=False); p[ix] = old
            errs.append(rel(g[ix], (lp - lm) / (2 * e)))
        out[e] = float(np.median(errs))
    if restore: restore()
    return out


# ---- deliberately broken backwards for the negative controls
def patch_asym():
    """NT-Xent gradient without the transposed (column) term of the similarity matrix."""
    orig = S.ntxent
    def bad(z, tau, stats=False):
        n2 = z.shape[0]; N = n2 // 2; idx = np.arange(n2); pos = (idx + N) % n2
        nrm = np.linalg.norm(z, axis=1, keepdims=True); zn = z / nrm; Sm = zn @ zn.T / tau; np.fill_diagonal(Sm, -np.inf)
        Sm -= Sm.max(1, keepdims=True); Pm = np.exp(Sm); Pm /= Pm.sum(1, keepdims=True); l = -np.log(Pm[idx, pos]).mean()
        dS = Pm.copy(); dS[idx, pos] -= 1; dS /= n2; dzn = dS @ zn / tau
        return l, (dzn - zn * (zn * dzn).sum(1, keepdims=True)) / nrm
    S.ntxent = bad; return lambda: setattr(S, "ntxent", orig)


def patch_nonorm():
    """NT-Xent gradient that forgets the 1/||z|| factor of the l2-normalisation Jacobian."""
    orig = S.ntxent
    def bad(z, tau, stats=False):
        l, dz = orig(z, tau); return l, dz * np.linalg.norm(z, axis=1, keepdims=True) ** 2
    S.ntxent = bad; return lambda: setattr(S, "ntxent", orig)


def patch_bn():
    """BN backward without the batch-mean terms (treats mu and var as constants)."""
    orig = BN.backward
    def bad(s_, dy):
        ax, sh = s_.ax, s_.sh; s_.g["gamma"] = (dy * s_.xh).sum(ax); s_.g["beta"] = dy.sum(ax)
        return dy * s_.p["gamma"].reshape(sh) * s_.inv.reshape(sh)
    BN.backward = bad; return lambda: setattr(BN, "backward", orig)


if __name__ == "__main__":
    rng = np.random.default_rng(0); ok = True; R = {}
    for tau in (0.5, 0.1):
        p_, e_ = loss_check(tau, rng); ok &= p_; R[f"ntxent_tau{tau}"] = max(e_)
    for head, tau, label in (("mlp", 0.5, "A"), ("mlp", 0.1, "B"), (None, 0.5, "C")):
        res, p_ = model_check(head, tau, label, rng); ok &= p_; R[f"model_{head}_tau{tau}"] = {k: max(v) for k, v in res.items()}
    P("eps sweep, median rel error on 12 entries of the first conv weight (real backward)")
    sweep = eps_sweep(); P(" ", {f"{e:.0e}": f"{v:.1e}" for e, v in sweep.items()}); R["eps_sweep_real"] = {str(k): v for k, v in sweep.items()}
    ctrl = {}
    for name, patch in (("no_transpose_term", patch_asym), ("no_l2norm_scale", patch_nonorm), ("bn_without_mean_terms", patch_bn)):
        sw = eps_sweep(patch); ctrl[name] = sw; R["eps_sweep_" + name] = {str(k): v for k, v in sw.items()}
        floor = min(sw.values()); fails = floor > 1e-3     # a real bug never gets small, at any eps
        P(f"negative control {name}: best median rel err over eps = {floor:.2e}, detected={fails}", {f"{e:.0e}": f"{v:.1e}" for e, v in sw.items()}); ok &= fails
    R["all_pass"] = bool(ok); json.dump(R, open(f"{HERE}/logs/gradcheck.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); es = list(sweep)
    ax[0].loglog(es, [sweep[e] for e in es], "o-", label="real backward", lw=2)
    for n_, sw in ctrl.items(): ax[0].loglog(es, [sw[e] for e in es], "x--", label="broken: " + n_)
    ax[0].set_xlabel("eps"); ax[0].set_ylabel("median relative error (first conv W)"); ax[0].set_title("eps sweep: real backward vs negative controls"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    nm = [k for k in R["model_mlp_tau0.5"]]; ax[1].barh(range(len(nm)), [R["model_mlp_tau0.5"][k] for k in nm]); ax[1].set_xscale("log"); ax[1].set_yticks(range(len(nm))); ax[1].set_yticklabels(nm, fontsize=6)
    ax[1].axvline(TOL, color="r", ls=":"); ax[1].set_title("max rel error per tensor (mlp head, tau 0.5)"); plt.tight_layout(); plt.savefig(f"{HERE}/figures/gradcheck_summary.png", dpi=130)
    P("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
