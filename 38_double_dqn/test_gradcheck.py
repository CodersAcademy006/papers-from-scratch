"""Finite-difference gradcheck, float64, central differences. Pass if median rel error < 1e-6 per tensor
(rel = |a-n| / max(|a|,|n|,1e-8)). The numeric loss recomputes the whole target at every perturbed theta, including the
double-Q selection argmax_a Q(s',a;theta), so this checks that treating y as a constant is exactly right: y is piecewise
constant in theta (argmax is discrete, evaluation uses the frozen theta^-), so the derivative of the full loss equals the
semi-gradient that td_loss computes. Also: eps sweep on the double-Q path, and target identities (Double <= DQN, equal when theta == theta^-)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nn import mlp, td_loss
from dqn import dqn_target, double_target

FLOOR, TOL = 1e-8, 1e-6


def make_loss(net, tgt, S, A, R, S2, D, gamma, kind):
    def loss(grad=False):
        qt = tgt.forward(S2)
        y = double_target(R, D, gamma, net.forward(S2), qt) if kind == "double" else dqn_target(R, D, gamma, qt)
        return td_loss(net, S, A, y)[0]  # leaves grads in net for the semi-gradient (y constant)
    return loss


def check(name, net, loss, rng, n=20, eps=1e-6, assert_tol=True):
    loss(); res = {}
    for k, P, G in net.param_list():
        G = G.copy(); errs = []
        for _ in range(n):
            idx = tuple(rng.integers(0, s) for s in P.shape); o = P[idx]
            P[idx] = o + eps; Lp = loss()
            P[idx] = o - eps; Lm = loss(); P[idx] = o
            num = (Lp - Lm) / (2 * eps); an = G[idx]
            errs.append(abs(num - an) / max(abs(num), abs(an), FLOOR))
        res[f"{name}.{k}"] = errs
        if assert_tol:
            print("%-22s median %.2e max %.2e" % (f"{name}.{k}", np.median(errs), max(errs)))
            assert np.median(errs) < TOL, (name, k)
    loss()
    return res


if __name__ == "__main__":
    r = np.random.default_rng(0); out = {}; B, nO, nA, g = 16, 6, 3, 0.99
    net = mlp(nO, nA, (16, 16), seed=1, dt=np.float64)
    tgt = mlp(nO, nA, (16, 16), seed=2, dt=np.float64)  # theta^- differs from theta, so selection and evaluation disagree
    S, S2 = r.standard_normal((B, nO)), r.standard_normal((B, nO)); A = r.integers(0, nA, B)
    R = r.standard_normal(B); D = (r.random(B) < 0.2).astype(np.float64)
    # target identities
    qo, qt = net.forward(S2), tgt.forward(S2)
    yd, yq = double_target(R, D, g, qo, qt), dqn_target(R, D, g, qt)
    assert np.all(yd <= yq + 1e-12), "double target must not exceed the max target"
    assert np.any(qo.argmax(1) != qt.argmax(1)) and np.any(yd < yq - 1e-9), "test batch must make the two targets differ"
    assert np.allclose(double_target(R, D, g, qt, qt), yq), "theta == theta^- gives the DQN target"
    assert np.allclose(yd[D == 1], R[D == 1]) and np.allclose(yq[D == 1], R[D == 1]), "terminal: y = r"
    print("target identities ok; mean (DQN - Double) = %.4f over %d/%d differing rows" % ((yq - yd).mean(), int((yq - yd > 1e-9).sum()), B))
    out.update(check("dqn_path", net, make_loss(net, tgt, S, A, R, S2, D, g, "dqn"), r))
    out.update(check("double_path", net, make_loss(net, tgt, S, A, R, S2, D, g, "double"), r))
    # eps sweep on the double-Q path: error vs step, expect a bowl (truncation error at large eps, round-off at tiny eps)
    sweep = {}
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]:
        e = check("sw", net, make_loss(net, tgt, S, A, R, S2, D, g, "double"), np.random.default_rng(5), n=30, eps=eps, assert_tol=False)
        flat = np.concatenate(list(e.values())); sweep[eps] = dict(median=float(np.median(flat)), max=float(flat.max()))
        print("eps %.0e  median %.2e  max %.2e" % (eps, sweep[eps]["median"], sweep[eps]["max"]))
    assert sweep[1e-6]["median"] < TOL
    json.dump({**{k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in out.items()}, "eps_sweep": {f"{k:.0e}": v for k, v in sweep.items()}},
              open("logs/gradcheck.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5)); ks = list(out)
    ax[0].barh(ks, [np.median(out[k]) for k in ks], color="#2a7f62"); ax[0].set_xscale("log"); ax[0].axvline(TOL, color="#555", ls="--")
    ax[0].set_xlabel("median relative error (log)"); ax[0].set_title("38 Double DQN gradcheck (float64, eps 1e-6)"); ax[0].invert_yaxis()
    ep = list(sweep); ax[1].loglog(ep, [sweep[e]["median"] for e in ep], "o-", label="median"); ax[1].loglog(ep, [sweep[e]["max"] for e in ep], "s--", label="max")
    ax[1].axhline(TOL, color="#555", ls=":"); ax[1].set_xlabel("finite-difference step eps"); ax[1].set_ylabel("relative error"); ax[1].legend()
    ax[1].set_title("eps sweep, double-Q target path")
    plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130); print("PASS")
