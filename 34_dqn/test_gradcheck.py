"""Finite-difference gradcheck, float64, central differences. Passes if median rel error < 1e-6 per tensor
(rel = |a-n| / max(|a|,|n|,1e-8)). Checks the TD loss with the target y held constant, on the CartPole MLP and the
full paper CNN (4x84x84 input, 16x8x8/4, 32x4x4/2, FC256)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nn import mlp, paper_cnn, td_loss

FLOOR, TOL = 1e-8, 1e-6


def check(name, net, x, a, y, rng, n=20, eps=1e-6):
    td_loss(net, x, a, y)
    res = {}
    for k, P, G in net.param_list():
        G = G.copy(); errs = []
        for _ in range(n):
            idx = tuple(rng.integers(0, s) for s in P.shape); o = P[idx]
            P[idx] = o + eps; Lp = td_loss(net, x, a, y)[0]
            P[idx] = o - eps; Lm = td_loss(net, x, a, y)[0]; P[idx] = o
            num = (Lp - Lm) / (2 * eps); an = G[idx]
            errs.append(abs(num - an) / max(abs(num), abs(an), FLOOR))
        res[f"{name}.{k}"] = errs
        print("%-14s median %.2e max %.2e" % (f"{name}.{k}", np.median(errs), max(errs)))
        assert np.median(errs) < TOL, (name, k)
    return res


if __name__ == "__main__":
    r = np.random.default_rng(0); out = {}
    net = mlp(4, 2, (16, 16), seed=1, dt=np.float64)
    x = r.standard_normal((8, 4)); a = r.integers(0, 2, 8)
    out.update(check("mlp", net, x, a, r.standard_normal(8) + 1, r))
    net = paper_cnn(3, seed=2, dt=np.float64)
    x = r.random((3, 4, 84, 84)); a = r.integers(0, 3, 3)
    out.update(check("cnn", net, x, a, r.standard_normal(3), r, n=12))
    # TD target with a real max: y = r + gamma * max Q(s'), constant wrt params (paper Eq. 3)
    s2 = r.random((3, 4, 84, 84)); y2 = r.standard_normal(3) + 0.99 * net.forward(s2).max(1)
    out.update(check("cnn_td", net, x, a, y2, r, n=4))
    json.dump({k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in out.items()}, open("logs/gradcheck.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(7, 5)); ks = list(out)
    ax.barh(ks, [np.median(out[k]) for k in ks], color="#2a7f62"); ax.set_xscale("log"); ax.axvline(TOL, color="#555", ls="--")
    ax.set_xlabel("median relative error (log)"); ax.set_title("34 DQN gradcheck (float64)"); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130); print("PASS")
