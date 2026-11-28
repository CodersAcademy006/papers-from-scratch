"""
Numerical gradient check for every from-scratch piece of the ViT, and for
the composed model.

Pass criterion, per the rule established in 10_unet entry 5: the MEDIAN
relative error over the checked entries, not the single worst. A network
with thousands of GELU units will always have a few activations within
float epsilon of a region where the central-difference estimate is a poor
approximation, and a worst-case-only criterion reports those as bugs. The
worst case is still computed, printed and plotted -- it is just not the
gate.

Every parameter tensor is checked on a random sample of its entries (the
model has 211k parameters; checking all of them numerically would need
422k forward passes).

Figure: figures/gradcheck_summary.png -- per-tensor relative error, log
scale, colored by status. Required of every script in this repo that
computes something worth seeing.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attention import MultiHeadSelfAttention
from layernorm import LayerNorm
from mlp import MLP, Linear
from patch_embed import PatchEmbedding
from vit import EncoderBlock, VisionTransformer, softmax_cross_entropy

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")

EPS = 1e-6
MEDIAN_TOL = 1e-6    # the gate
WORST_TOL = 1e-4     # reported, not gated
N_SAMPLES = 25       # entries sampled per parameter tensor

# Repo's validated status palette (same three colors used by 01-10).
C_OK, C_WARN, C_BAD = "#2E7D32", "#ED6C02", "#C62828"


def rel_err(a, b):
    return abs(a - b) / max(1e-12, abs(a) + abs(b))


def numeric_grad(f, p, idx):
    """Central difference of scalar loss f() w.r.t. p[idx], in place."""
    orig = p[idx]
    p[idx] = orig + EPS
    plus = f()
    p[idx] = orig - EPS
    minus = f()
    p[idx] = orig
    return (plus - minus) / (2 * EPS)


def check_tensor(name, f, p, g, rng, results):
    flat_idx = rng.choice(p.size, size=min(N_SAMPLES, p.size), replace=False)
    errs = []
    for fi in flat_idx:
        idx = np.unravel_index(fi, p.shape)
        errs.append(rel_err(numeric_grad(f, p, idx), g[idx]))
    errs = np.array(errs)
    med, worst = float(np.median(errs)), float(errs.max())
    status = "PASS" if med < MEDIAN_TOL else "FAIL"
    results.append((name, med, worst, status))
    flag = "" if status == "PASS" else "   <-- FAIL"
    print(f"  {name:<28} median {med:.3e}   worst {worst:.3e}   {status}{flag}")
    return status == "PASS"


def scalar_loss(out):
    """A fixed random projection of the output, so the checked scalar
    depends on every output element."""
    return float((out * scalar_loss.W[: out.size].reshape(out.shape)).sum())


def run_module(label, build, fwd, rng, results, x_shape):
    print(f"\n{label}")
    mod = build()
    x = rng.normal(size=x_shape)
    scalar_loss.W = rng.normal(size=int(np.prod(x_shape)) * 8)

    out = fwd(mod, x)
    dout = scalar_loss.W[: out.size].reshape(out.shape)
    dx = mod.backward(dout)

    ok = True
    params, grads = mod.params(), mod.grads()
    for name in sorted(params):
        ok &= check_tensor(f"{label}.{name}", lambda: scalar_loss(fwd(mod, x)),
                           params[name], grads[name], rng, results)
    # input gradient too, where the module returns one
    if dx is not None and dx.shape == x.shape:
        ok &= check_tensor(f"{label}.x", lambda: scalar_loss(fwd(mod, x)),
                           x, dx, rng, results)
    return ok


def main():
    rng = np.random.default_rng(0)
    results = []
    ok = True

    D, H, Np = 16, 4, 5

    ok &= run_module(
        "LayerNorm", lambda: LayerNorm(D),
        lambda m, x: m.forward(x), rng, results, (3, Np, D))

    ok &= run_module(
        "Linear", lambda: Linear(D, 7, seed=1),
        lambda m, x: m.forward(x), rng, results, (3, Np, D))

    ok &= run_module(
        "MSA", lambda: MultiHeadSelfAttention(D, H, p_drop=0.0, seed=2),
        lambda m, x: m.forward(x, train=False), rng, results, (3, Np, D))

    ok &= run_module(
        "MLP", lambda: MLP(D, 4 * D, p_drop=0.0, seed=3),
        lambda m, x: m.forward(x, train=False), rng, results, (3, Np, D))

    ok &= run_module(
        "EncoderBlock", lambda: EncoderBlock(D, H, 4 * D, p_drop=0.0, seed=4),
        lambda m, x: m.forward(x, train=False), rng, results, (3, Np, D))

    for mode in ("1d", "2d", "none"):
        ok &= run_module(
            f"PatchEmbed[{mode}]",
            lambda mode=mode: PatchEmbedding(8, 4, 3, D, pos_mode=mode, seed=5),
            lambda m, x: m.forward(x), rng, results, (3, 3, 8, 8))

    # Composed model, real loss, small but structurally identical config.
    print("\nVisionTransformer (composed, softmax cross-entropy)")
    model = VisionTransformer(img_size=8, patch_size=4, D=D, depth=2,
                              n_heads=H, mlp_ratio=4, p_drop=0.0, seed=6)
    x = rng.normal(size=(3, 3, 8, 8))
    y = rng.integers(0, 10, size=3)

    def loss_fn():
        return softmax_cross_entropy(model.forward(x, train=False), y)[0]

    loss, dlogits = softmax_cross_entropy(model.forward(x, train=False), y)
    model.backward(dlogits)
    params, grads = model.params(), model.grads()
    print(f"  loss {loss:.6f}, {model.n_params()} params in {len(params)} tensors")
    for name in sorted(params):
        ok &= check_tensor(f"ViT.{name}", loss_fn, params[name], grads[name],
                           rng, results)

    save_summary_figure(results)
    print("\n" + ("ALL GRADCHECKS PASS" if ok else "GRADCHECK FAILURES PRESENT"))
    return 0 if ok else 1


def save_summary_figure(results):
    os.makedirs(FIGDIR, exist_ok=True)
    names = [r[0] for r in results]
    med = np.array([r[1] for r in results])
    worst = np.array([r[2] for r in results])
    colors = [C_OK if m < MEDIAN_TOL and w < WORST_TOL
              else C_WARN if m < MEDIAN_TOL else C_BAD
              for m, w in zip(med, worst)]

    fig, ax = plt.subplots(figsize=(9, max(5, 0.19 * len(names))))
    ypos = np.arange(len(names))
    ax.barh(ypos, np.maximum(med, 1e-18), color=colors, height=0.72)
    ax.scatter(np.maximum(worst, 1e-18), ypos, s=9, color="#37474F", zorder=3,
               label="worst sampled entry")
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(MEDIAN_TOL, color="#37474F", ls="--", lw=1,
               label=f"median gate {MEDIAN_TOL:g}")
    ax.set_xlabel("relative error between analytic and numerical gradient")
    ax.set_title("11 ViT - gradient check, per parameter tensor\n"
                 "bar = median sampled entry (the pass gate), dot = worst sampled entry",
                 fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "gradcheck_summary.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
