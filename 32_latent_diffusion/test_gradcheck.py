"""Finite-difference check (float64, central differences) of
  A) the KL-regularised autoencoder: encoder, reparameterisation, KL term (kl_w raised to 0.5 so the KL path matters), decoder
  B) the latent-space U-Net (4 input channels, 8x8) through the L_simple loss.
Per tensor: median and max relative error over N sampled entries, with an absolute floor. Then an eps sweep (a correct gradient gives a V/U shape in eps:
truncation error on the right, round-off on the left; a real bug stays flat) and negative controls: known bugs are injected and the check MUST fail.
Saves figures/gradcheck_summary.png. Exit code 1 if anything is wrong, or if a negative control is NOT caught."""
import sys
from pathlib import Path
import numpy as np
from autoencoder import AE, Up
from unet import UNet, GN, Up2
from ddpm import schedule, loss_and_grads

EPS, N_SAMPLE, MEDIAN_TOL, MAX_TOL, ABS_FLOOR = 1e-5, 20, 1e-6, 1e-4, 1e-6
rel = lambda a, n: abs(a - n) / max(abs(a), abs(n), ABS_FLOOR)


def setup_ae():
    rng = np.random.default_rng(0); ae = AE(rng, zc=4, dtype=np.float64, kl_w=0.5)
    for _, p, _, _ in ae.params(): p += rng.standard_normal(p.shape) * 0.05
    x = np.tanh(rng.standard_normal((3, 1, 32, 32))); e = rng.standard_normal((3, 4, 8, 8))
    def f(): r, k = ae.loss_and_grads(x, e); return r + ae.kl_w * k
    return ae.params(), f


def setup_unet():
    rng = np.random.default_rng(1); net = UNet(rng, ch=16, tdim=16, dtype=np.float64, in_ch=4)
    for _, p, _, _ in net.params(): p += rng.standard_normal(p.shape) * 0.1
    _, _, abar = schedule(250, 4e-4, 0.08); x0 = rng.standard_normal((4, 4, 8, 8)); t = np.array([3, 60, 150, 249]); eps = rng.standard_normal(x0.shape)
    return net.params(), lambda: loss_and_grads(net, x0, t, eps, abar)


def num_grad(f, p, ix, eps):
    o = p[ix]; p[ix] = o + eps; lp = f(); p[ix] = o - eps; lm = f(); p[ix] = o; return (lp - lm) / (2 * eps)


def check(params, f, rng, eps=EPS, n=N_SAMPLE, verbose=False):
    """Returns {name: (median, max)} of relative errors."""
    f(); snap = {n_: g[k].copy() for n_, _, g, k in params}; out = {}
    for name, p, g, k in params:
        errs = []
        for i in rng.choice(p.size, size=min(n, p.size), replace=False):
            ix = np.unravel_index(i, p.shape); a = snap[name][ix]; nu = num_grad(f, p, ix, eps)
            errs.append(0.0 if max(abs(a), abs(nu)) < 1e-10 else rel(a, nu))
        out[name] = (float(np.median(errs)), float(np.max(errs)))
        if verbose: print(f"  {name:34s} median {out[name][0]:.2e} max {out[name][1]:.2e}", flush=True)
    return out


def passed(res): return all(m < MEDIAN_TOL and x < MAX_TOL for m, x in res.values())


class Bug:
    """Context manager that swaps a method for a buggy one."""
    def __init__(s, cls, name, fn): s.cls, s.name, s.fn = cls, name, fn
    def __enter__(s): s.old = getattr(s.cls, s.name); setattr(s.cls, s.name, s.fn)
    def __exit__(s, *a): setattr(s.cls, s.name, s.old)


def gn_bug(s, dy):  # drops the "subtract mean of dxh" term of the GroupNorm backward
    N, C, H, W = dy.shape; s.g["gamma"] = (dy * s.xh).sum((0, 2, 3)); s.g["beta"] = dy.sum((0, 2, 3))
    dxh = (dy * s.p["gamma"].reshape(1, -1, 1, 1)).reshape(N, s.G, -1); xh = s.xh.reshape(N, s.G, -1); m = dxh.shape[2]
    return (s.inv / m * (m * dxh - xh * (dxh * xh).sum(2, keepdims=True))).reshape(N, C, H, W)


def up_bug(s, dy):  # mean instead of sum over the 2x2 block
    N, C, H, W = dy.shape; return dy.reshape(N, C, H // 2, 2, W // 2, 2).mean((3, 5))


def ae_loss_bug(s, x, eps):  # logvar gradient forgets the 0.5 of d exp(lv/2)/d lv
    mu, lv = s.encode(x); z = mu + np.exp(0.5 * lv) * eps; xh = s.decode(z); d = xh - x; n = mu.size
    rec = float((d ** 2).mean()); kl = float((0.5 * (mu ** 2 + np.exp(lv) - 1 - lv)).mean()); dz = s.dec.backward(2 * d / d.size)
    dmu = dz + s.kl_w * mu / n; dlv = dz * eps * np.exp(0.5 * lv) + s.kl_w * 0.5 * (np.exp(lv) - 1) / n
    s.enc.backward(np.concatenate([dmu, dlv], 1)); return rec, kl


def main():
    rng = np.random.default_rng(0); import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ok = True; allres = {}
    for tag, setup in [("autoencoder", setup_ae), ("latent_unet", setup_unet)]:
        print(f"== {tag}: every tensor, eps={EPS}, {N_SAMPLE} entries each", flush=True); P, f = setup(); r = check(P, f, rng, verbose=True); allres[tag] = r
        ok &= passed(r); print(f"   -> {'PASS' if passed(r) else 'FAIL'}  ({len(r)} tensors, worst median {max(m for m, _ in r.values()):.2e})", flush=True)
    # eps sweep on one conv weight + one norm weight of each model
    print("== eps sweep (median rel error over 8 entries; V shape = healthy)", flush=True); sweep = {}; eps_list = [10.0 ** -k for k in range(1, 12)]
    for tag, setup, pick in [("autoencoder", setup_ae, ["enc.0.Conv.W", "dec.0.Conv.W"]), ("latent_unet", setup_unet, ["3.Conv.W", "4.GN.gamma"])]:
        P, f = setup(); sel = [q for q in P if q[0] in pick]; assert len(sel) == len(pick), (pick, [q[0] for q in P][:6])
        for q in sel:
            row = []
            for e in eps_list: row.append(check([q], f, np.random.default_rng(3), eps=e, n=8)[q[0]][0])
            sweep[f"{tag}:{q[0]}"] = row; best = int(np.argmin(row)); print(f"  {tag}:{q[0]:16s} " + " ".join(f"{v:.0e}" for v in row) + f"   best eps {eps_list[best]:.0e}", flush=True)
            shape_ok = 0 < best < len(eps_list) - 1 and row[0] > 10 * row[best] and row[-1] > 10 * row[best]; ok &= shape_ok; print(f"     V shape: {'yes' if shape_ok else 'NO'}", flush=True)
    # negative controls: each must be caught
    print("== negative controls (each must FAIL the check)", flush=True); neg = {}
    P, f = setup_unet()
    for nm, ctx in [("GroupNorm backward drops mean term", Bug(GN, "backward", gn_bug)), ("Up2 backward mean instead of sum", Bug(Up2, "backward", up_bug))]:
        with ctx: r = check(P, f, np.random.default_rng(5))
        caught = not passed(r); neg[nm] = max(x for _, x in r.values()); ok &= caught; print(f"  {nm:40s} max rel err {neg[nm]:.2e} -> {'CAUGHT' if caught else 'MISSED'}", flush=True)
    P, f = setup_ae()
    with Bug(AE, "loss_and_grads", ae_loss_bug): r = check(P, f, np.random.default_rng(5))
    caught = not passed(r); neg["AE logvar grad misses 0.5"] = max(x for _, x in r.values()); ok &= caught; print(f"  {'AE logvar grad misses 0.5':40s} max rel err {neg['AE logvar grad misses 0.5']:.2e} -> {'CAUGHT' if caught else 'MISSED'}", flush=True)
    Path("figures").mkdir(exist_ok=True); fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for tag, c in [("autoencoder", "C0"), ("latent_unet", "C1")]: ax[0].plot(range(len(allres[tag])), [max(m, 1e-16) for m, _ in allres[tag].values()], "o", label=tag, color=c)
    ax[0].axhline(MEDIAN_TOL, ls="--", color="k"); ax[0].set_yscale("log"); ax[0].set_xlabel("tensor index"); ax[0].set_ylabel("median rel error"); ax[0].legend(); ax[0].set_title("every tensor")
    for k, v in sweep.items(): ax[1].plot(eps_list, np.maximum(v, 1e-16), "o-", label=k)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("finite-difference eps"); ax[1].legend(fontsize=6); ax[1].set_title("eps sweep (V shape = correct gradient)")
    ax[2].bar(range(len(neg)), list(neg.values()), color="C3"); ax[2].set_xticks(range(len(neg))); ax[2].set_xticklabels([k[:22] for k in neg], rotation=20, fontsize=6); ax[2].axhline(MAX_TOL, ls="--", color="k"); ax[2].set_yscale("log")
    ax[2].set_title("negative controls (above line = caught)"); plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130)
    print("ALL GRADCHECKS PASSED" if ok else "GRADCHECK FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__": main()
