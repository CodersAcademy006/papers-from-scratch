"""Finite-difference check (float64) of the manual backward: gating (Wg, Wn), experts (W1,b1,W2,b2), GRUs, embeddings, output, with
importance loss and load loss on. Noise is fixed so the loss is a deterministic function of the weights. Median rel err per tensor with an abs floor.
eps noise-vs-bug test: truncation error shrinks ~eps^2, roundoff grows ~1/eps; a real bug gives the same error at every eps.
Negative control: drop the load-loss threshold gradient -> check must FAIL on the gate tensors."""
import sys, numpy as np
from moe import lm_init, lm_loss
FLOOR = 1e-8; TOL = 1e-5; EPSS = [1e-3, 1e-5, 1e-7]
def run(eps, drop=False, seed=1, verbose=True):
    rng = np.random.default_rng(seed); V, B, T, d, n, hid, k = 17, 5, 6, 6, 5, 4, 2
    P = lm_init(V, d, n, hid, seed=3)
    for kk in P: P[kk] = P[kk] + rng.standard_normal(P[kk].shape) * (0.5 if kk.startswith("m_W") else 0.3)  # gate weights big enough that loads/importances are uneven
    ids = rng.integers(0, V, (B, T)); tgt = rng.integers(0, V, (B, T)); lens = np.array([6, 4, 5, 3, 6]); mask = (np.arange(T)[None] < lens[:, None]).astype(float)
    noise = rng.standard_normal((int(mask.sum()), n)); wi, wl = 0.7, 0.9
    L, st, G = lm_loss(P, ids, tgt, mask, k, w_imp=wi, w_load=wl, noise=noise, drop_thr_grad=drop)
    f = lambda: lm_loss(P, ids, tgt, mask, k, w_imp=wi, w_load=wl, noise=noise, want_grads=False)[0]
    res = {}
    for kk in P:
        flat = P[kk].reshape(-1); idx = rng.choice(flat.size, min(30, flat.size), replace=False); errs = []
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[kk].reshape(-1)[i]; nu = (lp - lm) / (2 * eps); errs.append(abs(g - nu) / max(FLOOR, abs(g) + abs(nu)))
        res[kk] = float(np.median(errs))
    if verbose: print(f"eps={eps:g} imp_loss={st['imp_loss']:.4f} load_loss={st['load_loss']:.4f} " + " ".join(f"{k_}:{v:.1e}" for k_, v in res.items()))
    return res
if __name__ == "__main__":
    best = {}
    for e in EPSS:
        r = run(e)
        for kk, v in r.items(): best[kk] = min(best.get(kk, 9), v)
    bad = [kk for kk, v in best.items() if v > TOL]
    print("best-over-eps median rel err (max over tensors): %.2e" % max(best.values()), "| tensors above tol:", bad or "none")
    neg = run(1e-5, drop=True, verbose=False); gate_bad = [kk for kk in ("m_Wg", "m_Wn") if neg[kk] > TOL]
    print("negative control (threshold grad dropped): gate tensors flagged =", gate_bad, "->", "check CAN fail" if gate_bad else "CHECK IS BLIND")
    sys.exit(1 if bad or not gate_bad else 0)
