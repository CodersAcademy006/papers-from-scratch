"""float64 gradcheck of the manual LoRA backward + merge/init/rank checks + noise-vs-bug eps sweep + negative control."""
import sys
import numpy as np
import lora
from lora import MLP, ce, set_mode


def rel(a, b, floor=1e-8):
    return abs(a - b) / max(abs(a) + abs(b), floor)


def build(r=3, alpha=6., seed=0, mode='lora'):
    rng = np.random.default_rng(seed)
    base = MLP([7, 6, 5, 4], rng)
    m = set_mode(base, mode, rng, r=r, alpha=alpha, b_std=0.5)  # nonzero B so dA is not trivially 0
    for L in m.layers:
        L.b = rng.standard_normal(L.b.shape) * 0.1
        L.train = {'A', 'B', 'W', 'b'} if mode == 'lora' else L.train  # lora: check every tensor incl. frozen ones
    return m, rng


def check(m, x, y, eps, nent=25, rng=None):
    loss, d = ce(m.forward(x), y)
    gs = m.backward(d)
    worst = {}
    for k, L in enumerate(m.layers):
        for n, g in gs[k].items():
            p = getattr(L, n)
            errs = []
            for _ in range(nent):
                idx = tuple(rng.integers(0, s) for s in p.shape)
                o = p[idx]
                p[idx] = o + eps; lp = ce(m.forward(x), y)[0]
                p[idx] = o - eps; lm = ce(m.forward(x), y)[0]
                p[idx] = o
                errs.append(rel((lp - lm) / (2 * eps), g[idx]))
            worst[f"L{k}.{n}"] = float(np.median(errs))
    return worst


def main():
    import os, builtins
    os.makedirs("logs", exist_ok=True)
    logf = open("logs/gradcheck.log", "w")
    _p = builtins.print
    builtins.print = lambda *a, **k: (_p(*a, **k), _p(*a, file=logf, flush=True))  # tee to logs/gradcheck.log
    ok = True
    rng = np.random.default_rng(1)
    m, _ = build()
    x = rng.standard_normal((9, 7)); y = rng.integers(0, 4, 9)
    w = check(m, x, y, 1e-5, rng=rng); wm = max(w.values())
    print("gradcheck LoRA eps=1e-5 worst per-tensor median rel err %.2e over %d tensors" % (wm, len(w)))
    for k, v in sorted(w.items()): print("  %-6s %.2e" % (k, v))
    ok &= wm < 1e-6
    # input gradient through the whole stack
    loss, d = ce(m.forward(x), y); m.backward(d); dx = m.dx
    errs = []
    for _ in range(25):
        i, j = rng.integers(0, 9), rng.integers(0, 7)
        xp = x.copy(); xp[i, j] += 1e-5; xm = x.copy(); xm[i, j] -= 1e-5
        errs.append(rel((ce(m.forward(xp), y)[0] - ce(m.forward(xm), y)[0]) / 2e-5, dx[i, j]))
    print("gradcheck dx median rel err %.2e" % np.median(errs)); ok &= np.median(errs) < 1e-6
    # noise vs bug: error vs eps should be a U (truncation left, roundoff right), not a flat floor
    print("eps sweep (worst per-tensor median):")
    sweep = {}
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9]:
        sweep[eps] = max(check(m, x, y, eps, nent=15, rng=np.random.default_rng(2)).values())
        print("  eps %.0e  %.2e" % (eps, sweep[eps]))
    lo = min(sweep.values())
    ok &= lo < 1e-6 and sweep[1e-2] > 10 * lo and sweep[1e-9] > 10 * lo
    for mode in ['full', 'last']:
        mm, _ = build(mode=mode)
        wmode = check(mm, x, y, 1e-5, rng=rng)
        print("gradcheck mode=%s worst %.2e (%d tensors)" % (mode, max(wmode.values()), len(wmode))); ok &= max(wmode.values()) < 1e-6
    # negative control: drop the alpha/r scale from dB -> must fail
    orig = lora.Lin.backward
    def bad(s, dy):
        dx, g = orig(s, dy)
        if 'B' in g: g['B'] = g['B'] / s.scale
        return dx, g
    lora.Lin.backward = bad
    wb = max(check(m, x, y, 1e-5, rng=np.random.default_rng(3)).values())
    lora.Lin.backward = orig
    print("negative control (drop scale in dB) worst %.2e -> %s" % (wb, "FAILS as it should" if wb > 1e-3 else "CHECK TOO WEAK")); ok &= wb > 1e-3
    # B=0 init: output equals frozen pretrained model exactly
    r2 = np.random.default_rng(5); base = MLP([7, 6, 5, 4], r2); lm = set_mode(base, 'lora', r2, r=3, alpha=6.)
    d0 = np.abs(lm.forward(x) - base.forward(x)).max(); print("B=0 init: max |lora - base| = %.1e" % d0); ok &= d0 == 0.0
    # merge: W0 + s*B A gives the same logits
    m2, _ = build()
    dm = np.abs(m2.forward(x) - m2.merged().forward(x)).max(); print("merge: max |lora - merged| = %.2e" % dm); ok &= dm < 1e-12
    sv = np.linalg.svd(m2.layers[0].delta(), compute_uv=False); nr = int((sv > 1e-10 * sv[0]).sum())
    print("delta W numerical rank %d (r=3), scale %.2f (alpha/r = 2)" % (nr, m2.layers[0].scale)); ok &= nr <= 3 and m2.layers[0].scale == 2.0
    for L in m2.layers: L.train = {'A', 'B'}
    exp = sum(3 * (L.W.shape[0] + L.W.shape[1]) for L in m2.layers)
    print("trainable %d expected sum r(in+out) %d" % (m2.n_trainable(), exp)); ok &= m2.n_trainable() == exp
    print("GRADCHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
