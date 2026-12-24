"""Finite-difference check of the manual backward (2-layer LSTM enc/dec, padded source and target, float64). Median rel err per tensor."""
import numpy as np, sys
from seq2seq import init, loss_grads
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4; L = 2  # eps 1e-6 and 1e-7 are dominated by float64 round-off on small gradients (error grows as eps shrinks), 1e-4 is clean
rng = np.random.default_rng(1); Vs, Vt, B, Ts, Tt = 11, 13, 4, 5, 6
p = init(Vs, Vt, 5, 7, L, seed=3, dtype=np.float64, r=0.5)
for k in p:
    if k[0] == "b": p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.3
src = rng.integers(1, Vs, (B, Ts)); sl = np.array([5, 3, 4, 2]); smask = (np.arange(Ts)[None] < sl[:, None]).astype(float)
tout = rng.integers(1, Vt, (B, Tt)); tl = np.array([6, 4, 5, 3]); tmask = (np.arange(Tt)[None] < tl[:, None]).astype(float)
tin = np.concatenate([np.ones((B, 1), int), tout[:, :-1]], 1)
L0, G = loss_grads(p, src, smask, tin, tout, tmask, L); bad = 0
for k in p:
    flat = p[k].reshape(-1); idx = rng.choice(flat.size, min(40, flat.size), replace=False); errs = []
    for i in idx:
        o = flat[i]; flat[i] = o + EPS; lp = loss_grads(p, src, smask, tin, tout, tmask, L, False)[0]
        flat[i] = o - EPS; lm = loss_grads(p, src, smask, tin, tout, tmask, L, False)[0]; flat[i] = o
        g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * EPS); errs.append(abs(g - n) / max(abs(g), abs(n), 1e-6))
    med = np.median(errs); bad += med > 1e-5; print(f"{k:4s} median {med:.2e} max {max(errs):.2e}", "OK" if med < 1e-5 else "FAIL")
print("loss", L0, "FAILED" if bad else "ALL OK"); sys.exit(int(bad))
