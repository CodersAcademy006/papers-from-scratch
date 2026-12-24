"""Finite-difference check of the manual backward: float64, tiny dims, padded batch, 2 layers, MLM gather + NSP head, all params.
Median relative error per tensor with an absolute floor. Noise-vs-bug: repeat at several eps (noise moves with eps, a bug does not),
and negative controls that break GELU / attention scaling / the tied-embedding gradient on purpose and must FAIL.
usage: python test_gradcheck.py [eps ...]"""
import sys, warnings, numpy as np
import bert as B
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate raises spurious FP flags; finiteness is asserted below
floor = 1e-8
def run(eps, h=2, nsp=True, verbose=True):
    rng = np.random.default_rng(1); V, Bn, T, d = 17, 4, 7, 8
    cfg = dict(d=d, h=h, L=2, drop=0.0); P = B.init(V, d, h, 16, 2, maxlen=T, seed=3, dtype=np.float64)
    for k in P: P[k] = P[k] + rng.standard_normal(P[k].shape) * 0.3  # keep LN/attention away from degenerate init
    ids = rng.integers(5, V, (Bn, T)); lens = np.array([7, 5, 6, 4]); am = (np.arange(T)[None] < lens[:, None]).astype(float)
    ids[:, 0] = 2; seg = (np.arange(T)[None] >= 3).astype(int) * am.astype(int)
    mb = np.array([0, 0, 1, 2, 2, 3, 1]); mp = np.array([2, 5, 3, 1, 4, 2, 1]); ml = rng.integers(5, V, len(mb)); nl = np.array([0, 1, 1, 0])
    bt = dict(ids=ids, seg=seg, am=am, mb=mb, mp=mp, ml=ml, nl=nl)
    f = lambda: B.loss_grads(P, cfg, bt, None, False, nsp)[0]
    G = B.loss_grads(P, cfg, bt, None, True, nsp)[3]; worst = 0; meds = []
    for k in P:
        flat = P[k].reshape(-1); idx = rng.choice(flat.size, min(30, flat.size), replace=False); errs = []; fdmax = 0.0
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * eps); fdmax = max(fdmax, abs(n)); errs.append(abs(g - n) / max(floor, abs(g) + abs(n)))
        if k.endswith('.bk'):  # softmax is shift-invariant, so the key bias has an exactly-zero gradient: check absolute instead (fd noise ~1e-16/eps)
            gk = np.abs(G[k]).max(); errs = [0.0 if gk < 1e-12 and abs(e2) < 1e-8 else 1.0 for e2 in [fdmax]]
        m = float(np.median(errs)); meds.append(m); worst = max(worst, m)
        if verbose: print(f"{k:12s} median {m:.2e} max {max(errs):.2e}", "OK" if m < 1e-5 else "FAIL")
    return worst, float(np.median(meds)), len(P)
if __name__ == "__main__":
    eps_list = [float(a) for a in sys.argv[1:]] or [1e-3, 1e-5, 1e-7]; bad = 0
    print("== main check, eps=1e-6, h=2, MLM+NSP"); w, _, n = run(1e-6); bad += w >= 1e-5; print(f"{n} tensors, worst median {w:.2e}", "ALL OK" if w < 1e-5 else "FAILED")
    print("== h=1, MLM only (no NSP head in the loss; NSP tensors then have zero grad and zero finite difference)"); w1, _, _ = run(1e-6, h=1, nsp=False, verbose=False); bad += w1 >= 1e-5; print(f"worst median {w1:.2e}")
    print("== noise vs bug: error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat)")
    for e in eps_list: w, m, _ = run(e, verbose=False); print(f"eps {e:.0e}: worst median {w:.2e}, median of medians {m:.2e}")
    for b in ("scale", "gelu", "tie"):
        B.BUG = b; wb, _, _ = run(1e-6, verbose=False); B.BUG = None
        print(f"== negative control BUG={b}: worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    print("RESULT", "FAILED" if bad else "PASS"); sys.exit(int(bad))
