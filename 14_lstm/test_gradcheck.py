"""Gradcheck against the TRUNCATED gradient: numeric side feeds the recurrent inputs y(t-1) as constants taken from
the base pass (stop-gradient), which is exactly what A.1.2 sets to zero. Full-BPTT numerics would not match by design."""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lstm import LSTM
from reber import embedded, onehot, SYM
r = np.random.default_rng(0)
net = LSTM(7, 7, 3, 2, lambda b: -(b + 1), seed=1, wr=0.5)
seq = embedded(r); X = onehot(seq[:-1]); T_ = onehot(seq[1:])
L, G, _ = net.loss_grads(X, T_)
zfix = [c[0].copy() for c in net.cache]
res = {}
for k, P in net.p.items():
    errs = []
    for _ in range(25):
        idx = tuple(r.integers(0, s) for s in P.shape); o = P[idx]; e = 1e-6
        P[idx] = o + e; Lp = net.loss_grads(X, T_, zfix)[0]
        P[idx] = o - e; Lm = net.loss_grads(X, T_, zfix)[0]; P[idx] = o
        n = (Lp - Lm) / (2 * e); a = G[k][idx]
        errs.append(abs(n - a) / max(abs(n), abs(a), 1e-9))
    res[k] = errs
    print("%-5s median %.2e max %.2e" % (k, np.median(errs), max(errs)))
    assert np.median(errs) < 1e-6, k
fig, ax = plt.subplots(figsize=(7, 3.5))
m = [np.median(v) for v in res.values()]
ax.barh(list(res), m, color="#2a7f62"); ax.set_xscale("log"); ax.axvline(1e-6, color="#555", ls="--")
ax.set_xlabel("median relative error (log)"); ax.set_title("14 LSTM gradcheck vs truncated gradient"); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130); print("PASS")
