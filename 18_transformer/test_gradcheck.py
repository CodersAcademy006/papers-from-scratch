"""Finite-difference check of the manual backward: float64, tiny dims, padded src+tgt, 2 enc + 2 dec layers, all params.
Median relative error per tensor with an absolute floor. Noise-vs-bug: repeat at several eps (noise moves with eps, a bug does not),
and a negative control that breaks the attention backward on purpose and must FAIL.
usage: python test_gradcheck.py [eps ...]"""
import sys, numpy as np
import transformer as T
floor = 1e-8
def run(eps, pe=True, h=2, verbose=True):
    rng = np.random.default_rng(1); Vs, Vt, B, Ts, Tt = 11, 13, 4, 5, 6
    cfg = dict(d=8, h=h, L=2, pe=pe, drop=0.0); P = T.init(Vs, Vt, 8, h, 16, 2, seed=3, dtype=np.float64)
    for k in P: P[k] = P[k] + rng.standard_normal(P[k].shape) * 0.3  # keep LN/attention away from degenerate init
    src = rng.integers(1, Vs, (B, Ts)); sm = (np.arange(Ts)[None] < np.array([5, 3, 4, 2])[:, None]).astype(float)
    tout = rng.integers(1, Vt, (B, Tt)); tm = (np.arange(Tt)[None] < np.array([6, 4, 5, 3])[:, None]).astype(float)
    tin = np.concatenate([np.ones((B, 1), int), tout[:, :-1]], 1)
    f = lambda: T.loss_grads(P, cfg, src, sm, tin, tout, tm, None, False)[0]
    _, _, G, _ = T.loss_grads(P, cfg, src, sm, tin, tout, tm); worst = 0; meds = []
    for k in P:
        flat = P[k].reshape(-1); idx = rng.choice(flat.size, min(30, flat.size), replace=False); errs = []
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * eps); errs.append(abs(g - n) / max(floor, abs(g) + abs(n)))
        m = float(np.median(errs)); meds.append(m); worst = max(worst, m)
        if verbose: print(f"{k:12s} median {m:.2e} max {max(errs):.2e}", "OK" if m < 1e-5 else "FAIL")
    return worst, float(np.median(meds)), len(P)
if __name__ == "__main__":
    eps_list = [float(a) for a in sys.argv[1:]] or [1e-3, 1e-5, 1e-7]; bad = 0
    print("== main check, eps=1e-6, h=2, PE on"); w, _, n = run(1e-6); bad += w >= 1e-5; print(f"{n} tensors, worst median {w:.2e}", "ALL OK" if w < 1e-5 else "FAILED")
    print("== PE off, h=1"); w1, _, _ = run(1e-6, pe=False, h=1, verbose=False); bad += w1 >= 1e-5; print(f"worst median {w1:.2e}")
    print("== noise vs bug: error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat)")
    for e in eps_list: w, m, _ = run(e, verbose=False); print(f"eps {e:.0e}: worst median {w:.2e}, median of medians {m:.2e}")
    T.BUG = True; wb, _, _ = run(1e-6, verbose=False); T.BUG = False
    print(f"== negative control (attention backward without 1/sqrt(d_k)): worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    print("RESULT", "FAILED" if bad else "PASS"); sys.exit(int(bad))
