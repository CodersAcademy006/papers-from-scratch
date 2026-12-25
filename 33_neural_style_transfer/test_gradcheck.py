"""Gradcheck of dL/d(image) for the style-transfer loss, float64, central differences,
real pretrained VGG19 weights, real image crops.

Checks (each: median relative error with an absolute floor over sampled pixels):
  1. content-only, 2. style-only, 3. total loss, 4. every style layer alone (conv1_1..conv5_1),
  5. max-pool variant, 6. float32 forward agrees with float64.
  eps sweep on a few pixels (V shape expected), and three negative controls that MUST be caught:
  no ReLU mask in backward, flipped conv kernel in backward, wrong Gram normalisation.
Writes logs/gradcheck.log, logs/gradcheck.json, figures/gradcheck_summary.png.
"""
import os, sys, json, time
import numpy as np
import vgg, nst

HERE = os.path.dirname(os.path.abspath(__file__))
S = 32            # crop size, divisible by 16 (4 pools)
NPIX = 120        # sampled coordinates per check
FLOOR = 1e-8      # absolute floor in the relative error denominator (scaled below)
PASS_MED = 1e-5   # median rel err threshold
EPS = 1e-3        # base eps (image values are ~1e2, loss is smooth between ReLU kinks)


def build(net, alpha, beta, layers=None, dtype=np.float64, bug=None):
    c = nst.load_image("eiffel.jpg", S)
    s = nst.load_image("starry_night.jpg", S)
    sl = layers or nst.STYLE_LAYERS
    return nst.Problem(net, c, s, alpha=alpha, beta=beta, style_layers=sl, dtype=dtype, bug=bug), c


def numgrad(prob, x, idx, eps):
    out = np.zeros(len(idx))
    for k, i in enumerate(idx):
        xp = x.copy(); xp.flat[i] += eps
        xm = x.copy(); xm.flat[i] -= eps
        out[k] = (prob.loss_grad(xp)[0] - prob.loss_grad(xm)[0]) / (2 * eps)
    return out


def rel_err(a, n):
    scale = max(np.abs(a).max(), 1e-30)
    return np.abs(a - n) / np.maximum(np.abs(a) + np.abs(n), FLOOR * scale * 1e3)


def check(prob, x, idx, eps=EPS):
    L, g = prob.loss_grad(x)
    n = numgrad(prob, x, idx, eps)
    a = g.ravel()[idx]
    r = rel_err(a, n)
    return float(np.median(r)), float(np.percentile(r, 90)), float(np.max(r))


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    net = vgg.VGG(pool="avg")
    res = {}
    lines = []

    def log(s):
        print(s, flush=True); lines.append(s)

    # start from the content crop plus noise so ReLUs are in a typical regime
    base, c = build(net, 1.0, 1.0)
    x = base.c0.astype(np.float64) + rng.normal(0, 10, base.c0.shape)
    idx = rng.choice(x.size, NPIX, replace=False)
    log("image %dx%d, %d sampled pixels, eps=%g, float64, real VGG19 weights" % (S, S, NPIX, EPS))

    # 1-3: content, style, total (alpha/beta isolate the term)
    for name, a, b in [("content_only", 1.0, 0.0), ("style_only", 0.0, 1.0), ("total", 1.0, 1e3)]:
        p, _ = build(net, a, b)
        m, p90, mx = check(p, x, idx)
        res[name] = (m, p90, mx)
        log("%-16s median %.2e  p90 %.2e  max %.2e  %s" % (name, m, p90, mx, "PASS" if m < PASS_MED else "FAIL"))

    # 4: each style layer alone
    for l in nst.STYLE_LAYERS:
        p, _ = build(net, 0.0, 1.0, layers=[l])
        m, p90, mx = check(p, x, idx)
        res["style_" + l] = (m, p90, mx)
        log("%-16s median %.2e  p90 %.2e  max %.2e  %s" % ("style_" + l, m, p90, mx, "PASS" if m < PASS_MED else "FAIL"))

    # 5: max pooling variant
    netm = vgg.VGG(weights=net.w, pool="max")
    p, _ = build(netm, 1.0, 1e3)
    m, p90, mx = check(p, x, idx)
    res["total_maxpool"] = (m, p90, mx)
    log("%-16s median %.2e  p90 %.2e  max %.2e  %s" % ("total_maxpool", m, p90, mx, "PASS" if m < PASS_MED else "FAIL"))

    # 6: float32 vs float64 agreement (guards the float32 runs)
    p64, _ = build(net, 1.0, 1e3)
    p32, _ = build(net, 1.0, 1e3, dtype=np.float32)
    L64, g64 = p64.loss_grad(x)
    L32, g32 = p32.loss_grad(x.astype(np.float32))
    dl = abs(L32 - L64) / abs(L64)
    dg = np.linalg.norm(g32 - g64) / np.linalg.norm(g64)
    res["f32_vs_f64"] = (float(dl), float(dg), 0.0)
    log("float32 vs float64: loss rel diff %.2e, grad rel diff %.2e  %s" % (dl, dg, "PASS" if dg < 1e-3 else "FAIL"))

    # eps sweep on the total loss
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    p, _ = build(net, 1.0, 1e3)
    L, g = p.loss_grad(x)
    sub = idx[:30]
    sweep = []
    for e in eps_list:
        n = numgrad(p, x, sub, e)
        sweep.append(float(np.median(rel_err(g.ravel()[sub], n))))
    log("eps sweep (median rel err): " + "  ".join("%g:%.1e" % (e, v) for e, v in zip(eps_list, sweep)))
    res["eps_sweep"] = dict(eps=eps_list, err=sweep)
    sweep_ok = min(sweep) < 1e-6 and sweep[0] > 10 * min(sweep) and sweep[-1] > 10 * min(sweep)
    log("eps sweep U/V shape (both ends worse than the minimum by 10x): %s" % ("PASS" if sweep_ok else "FAIL"))

    # negative controls, each must be flagged (median rel err > 1e-3)
    neg = {}
    for name, netb, bug in [("no_relu_mask", vgg.VGG(weights=net.w, bug="no_relu_mask"), None),
                            ("flip_kernel", vgg.VGG(weights=net.w, bug="flip_kernel"), None),
                            ("wrong_gram_norm", net, "wrong_norm")]:
        pb, _ = build(netb, 1.0, 1e3, bug=bug)
        # compare buggy analytic grad with numerical grad of the CORRECT loss
        pg, _ = build(net, 1.0, 1e3)
        _, gb = pb.loss_grad(x)
        n = numgrad(pg, x, idx, EPS)
        r = rel_err(gb.ravel()[idx], n)
        m = float(np.median(r))
        neg[name] = m
        log("negative control %-16s median rel err %.2e  %s" % (name, m, "CAUGHT" if m > 1e-3 else "MISSED"))
    res["negative_controls"] = neg

    ok = (all(res[k][0] < PASS_MED for k in res if k not in ("eps_sweep", "negative_controls", "f32_vs_f64"))
          and dg < 1e-3 and sweep_ok and all(v > 1e-3 for v in neg.values()))
    log("OVERALL: %s  (%.0fs)" % ("PASS" if ok else "FAIL", time.time() - t0))
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    open(os.path.join(HERE, "logs", "gradcheck.log"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(passed=bool(ok), results=res), open(os.path.join(HERE, "logs", "gradcheck.json"), "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].loglog(eps_list, sweep, "o-"); ax[0].set_xlabel("eps"); ax[0].set_ylabel("median rel err")
        ax[0].set_title("eps sweep, total loss (U shape = correct)")
        names = [k for k in res if k not in ("eps_sweep", "negative_controls", "f32_vs_f64")] + ["BUG " + k for k in neg]
        vals = [res[k][0] for k in res if k not in ("eps_sweep", "negative_controls", "f32_vs_f64")] + list(neg.values())
        cols = ["tab:green"] * (len(names) - len(neg)) + ["tab:red"] * len(neg)
        ax[1].barh(names, vals, color=cols); ax[1].set_xscale("log"); ax[1].axvline(PASS_MED, color="k", ls="--")
        ax[1].set_xlabel("median rel err"); ax[1].set_title("gradient checks (green) and injected bugs (red)")
        plt.tight_layout(); plt.savefig(os.path.join(HERE, "figures", "gradcheck_summary.png"), dpi=120)
    except Exception as e:
        log("figure skipped: %r" % e)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
