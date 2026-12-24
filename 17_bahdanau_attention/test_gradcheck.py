"""Finite-difference check of the manual backward, float64, tiny dims, padded source and target. Median rel err per tensor, abs floor in denominator.
usage: python test_gradcheck.py [eps]. Weights perturbed by N(0, 0.5) so gate/attention gradients sit above float64 round-off."""
import numpy as np, sys
from attn_nmt import init, loss_grads
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
rng = np.random.default_rng(1); Vs, Vt, B, Ts, Tt = 11, 13, 4, 5, 6
p = init(Vs, Vt, 5, 4, 7, 6, 3, 4, seed=3, dtype=np.float64)
for k in p: p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.5
src = rng.integers(1, Vs, (B, Ts)); sl = np.array([5, 3, 4, 3]); smask = (np.arange(Ts)[None] < sl[:, None]).astype(float)
tout = rng.integers(1, Vt, (B, Tt)); tl = np.array([6, 4, 5, 3]); tmask = (np.arange(Tt)[None] < tl[:, None]).astype(float)
tin = np.concatenate([np.zeros((B, 1), int), tout[:, :-1]], 1)
L, G = loss_grads(p, src, smask, tin, tout, tmask); bad = 0
for k in p:
    flat = p[k].reshape(-1); idx = rng.choice(flat.size, min(40, flat.size), replace=False); errs = []
    for i in idx:
        o = flat[i]; flat[i] = o + EPS; lp = loss_grads(p, src, smask, tin, tout, tmask, False)[0]
        flat[i] = o - EPS; lm = loss_grads(p, src, smask, tin, tout, tmask, False)[0]; flat[i] = o
        g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * EPS); errs.append(abs(g - n) / max(1e-8, abs(g) + abs(n)))
    med = np.median(errs); bad += med > 1e-5; print(f"{k:5s} median {med:.2e} max {max(errs):.2e}", "OK" if med < 1e-5 else "FAIL")
print("loss", L, "eps", EPS, "FAILED" if bad else "ALL OK"); sys.exit(bad)
