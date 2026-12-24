"""float64 gradcheck of the full MAE: encoder on the visible subset only, decoder with mask
tokens, loss on masked patches only. Central differences, eps sweep, negative control,
and an invariance check (encoder output must not depend on hidden pixels).
usage: python test_gradcheck.py   (exit 1 on failure; writes logs/gradcheck.log, figures/gradcheck_summary.png)"""
import os, sys, warnings
import numpy as np
# macOS Accelerate numpy raises spurious FP-flag RuntimeWarnings from float64 matmul with finite results; the checks below assert finiteness through the error values
warnings.filterwarnings('ignore', message='.*encountered in matmul')
from mae import MAE, patchify, random_masking, make_target, mae_loss

HERE = os.path.dirname(os.path.abspath(__file__))
EPS_SWEEP = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
MAIN_EPS, TOL, PER_PARAM = 1e-5, 1e-5, 5
lines = []
def log(s=""):
    print(s, flush=True); lines.append(s)


def setup(norm, seed=0):
    rng = np.random.default_rng(seed)
    m = MAE(img=16, P=4, C=3, D=8, depth=2, heads=2, dD=8, ddepth=1, dheads=2, seed=seed)
    # nonzero mask token / biases so every parameter has a live gradient path
    m.mask_token[:] = rng.normal(0, 0.3, m.mask_token.shape)
    for k, v in m.params().items():
        if k.endswith(".b") or k.endswith("beta"):
            v[:] = rng.normal(0, 0.1, v.shape)
        if k.endswith("gamma"):
            v[:] = 1 + rng.normal(0, 0.1, v.shape)
    x = rng.normal(size=(3, 3, 16, 16))
    patches = patchify(x, 4)
    ids_keep, mask = random_masking(3, m.N, 0.75, rng)
    target = make_target(patches, norm)[0]
    return m, patches, ids_keep, mask, target


def loss_of(m, patches, ids_keep, mask, target):
    return mae_loss(m.forward(patches, ids_keep), target, mask)[0]


def analytic(m, patches, ids_keep, mask, target, grad_mask=None):
    pred = m.forward(patches, ids_keep)
    _, dpred, _ = mae_loss(pred, target, mask if grad_mask is None else grad_mask)
    m.backward(dpred)
    return {k: v.copy() for k, v in m.grads().items()}


def numeric(m, key, idxs, args, eps):
    p = m.params()[key]; out = []
    for idx in idxs:
        old = p[idx]
        p[idx] = old + eps; lp = loss_of(m, *args)
        p[idx] = old - eps; lm = loss_of(m, *args)
        p[idx] = old
        out.append((lp - lm) / (2 * eps))
    return np.array(out)


def check(norm, grad_mask_all=False):
    """Returns {eps: worst rel err over all params}, and per-param errors at MAIN_EPS."""
    m, patches, ids_keep, mask, target = setup(norm)
    args = (patches, ids_keep, mask, target)
    g = analytic(m, *args, grad_mask=np.ones_like(mask) if grad_mask_all else None)
    rng = np.random.default_rng(1)
    worst = {e: 0.0 for e in EPS_SWEEP}; per = {}
    for key, p in m.params().items():
        flat = rng.choice(p.size, size=min(PER_PARAM, p.size), replace=False)
        idxs = [np.unravel_index(i, p.shape) for i in flat]
        a = np.array([g[key][i] for i in idxs])
        for e in EPS_SWEEP:
            n = numeric(m, key, idxs, args, e)
            rel = np.abs(a - n) / np.maximum(np.abs(a) + np.abs(n), 1e-10)
            # entries with both |a|,|n| below 1e-9 are structurally zero, count as exact
            rel[(np.abs(a) < 1e-9) & (np.abs(n) < 1e-9)] = 0.0
            worst[e] = max(worst[e], rel.max())
            if e == MAIN_EPS:
                per[key] = rel.max()
    return worst, per


def invariance():
    """Change pixels of hidden patches only: encoder output must be bit-identical."""
    m, patches, ids_keep, mask, _ = setup(True)
    a = m.encode(patches, ids_keep).copy()
    p2 = patches.copy(); hid = mask.astype(bool)
    p2[hid] = np.random.default_rng(5).normal(size=p2[hid].shape)
    b = m.encode(p2, ids_keep)
    return float(np.abs(a - b).max())


def main():
    ok = True
    log("float64 gradcheck, 50_mae: img16 P4 (N=16), enc D8 x2, dec D8 x1, mask 75% (4 visible), B=3")
    log(f"{len(setup(True)[0].params())} parameter tensors, {PER_PARAM} random entries each, central differences")
    sweeps = {}
    for norm in (True, False):
        worst, per = check(norm)
        sweeps[norm] = worst
        log(f"\n[target normalised={norm}] worst rel err per eps:")
        for e in EPS_SWEEP:
            log(f"  eps={e:.0e}  {worst[e]:.3e}")
        bad = {k: v for k, v in per.items() if v > TOL}
        log(f"  per-param worst rel err at eps={MAIN_EPS:.0e}: max {max(per.values()):.3e}  (tol {TOL:.0e})")
        for k in ("embed.W", "mask_token", "enc0.attn.U_qkv", "dec0.mlp.fc1.W", "head.W", "ln_e.gamma"):
            log(f"    {k:22s} {per[k]:.3e}")
        if bad:
            ok = False; log(f"  FAIL params over tol: {bad}")
    # negative control: analytic gradient computed as if loss covered all patches (wrong), numeric uses true loss
    worst_bad, per_bad = check(True, grad_mask_all=True)
    log(f"\n[negative control] gradient from all-patch loss vs numeric of masked loss: worst rel err {worst_bad[MAIN_EPS]:.3e}, "
        f"{sum(v > TOL for v in per_bad.values())}/{len(per_bad)} params over tol")
    if worst_bad[MAIN_EPS] < 1e-2:
        ok = False; log("  FAIL: negative control did not trip, gradcheck is too weak")
    inv = invariance()
    log(f"\n[invariance] max |encoder(hidden pixels A) - encoder(hidden pixels B)| = {inv:.1e}")
    if inv != 0.0:
        ok = False; log("  FAIL: encoder sees hidden patches")
    log("\nRESULT: " + ("PASS" if ok else "FAIL"))
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    open(os.path.join(HERE, "logs", "gradcheck.log"), "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for norm, w in sweeps.items():
            ax.loglog(EPS_SWEEP, [max(w[e], 1e-16) for e in EPS_SWEEP], "o-", label=f"normalised target={norm}")
        ax.axhline(TOL, color="gray", ls="--", lw=0.8, label="tol 1e-5")
        ax.axhline(worst_bad[MAIN_EPS], color="red", ls=":", label="negative control")
        ax.set_xlabel("eps"); ax.set_ylabel("worst relative error"); ax.legend(fontsize=7); ax.set_title("MAE gradcheck (float64)")
        fig.tight_layout(); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "gradcheck_summary.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
