"""float64 central-difference gradcheck of the A3C loss (policy gradient with constant advantage + value MSE + entropy bonus) through the
shared trunk. rel = |a-n| / max(|a|,|n|,1e-8); pass if median rel < 1e-6 per tensor. Also:
 - stop-gradient check: analytic grad with adv=None (A = R - V computed inside) equals the grad with adv frozen at its value;
 - n-step return vs a brute-force double loop (terminals, time-limit truncations);
 - eps sweep + negative control: rel error vs finite-difference step for the correct gradient and 3 injected bugs. Correct = V-shape that
   bottoms out far below 1e-6; a bug = floor that does not move with eps."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from a3c import Net, a3c_loss, init_theta, nparams, nstep_returns, softmax

FLOOR, TOL = 1e-8, 1e-6
os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)


def make(seed, n=24, nobs=5, nact=3, H=12):
    r = np.random.default_rng(seed); th = init_theta(nobs, nact, H, seed); th = th + 0.3 * r.standard_normal(th.shape)  # 0.01 head gain: un-trivialise
    net = Net(nobs, nact, th, np.zeros_like(th), H); obs = r.standard_normal((n, nobs)); act = r.integers(0, nact, n)
    return net, obs, act, r.standard_normal(n) * 2, r.standard_normal(n)


def check(net, obs, act, ret, adv, rng, kw, n=12, eps=1e-3, bug=None):
    a3c_loss(net, obs, act, ret, adv, bug=bug, **kw); res = {}; Gs = {k: G.copy() for k, G in net.G.items()}  # net.G is overwritten by every evaluation
    for k, P in net.P.items():
        G = Gs[k]; errs = []
        for _ in range(n):
            idx = tuple(rng.integers(0, s) for s in P.shape); o = P[idx]
            f = lambda d: (P.__setitem__(idx, o + d), a3c_loss(net, obs, act, ret, adv, **kw)["loss"])[1]
            num = (8 * (f(eps) - f(-eps)) - (f(2 * eps) - f(-2 * eps))) / (12 * eps); P[idx] = o  # 4th-order stencil, error ~eps^4
            errs.append(abs(num - G[idx]) / max(abs(num), abs(G[idx]), FLOOR))
        res[k] = errs
    return res


def sweep(net, obs, act, ret, adv, kw, eps_list, bug, rng, n=2):
    a3c_loss(net, obs, act, ret, adv, bug=bug, **kw); gs = {k: G.copy() for k, G in net.G.items()}
    idxs = [(k, P, tuple(rng.integers(0, s) for s in P.shape)) for k, P in net.P.items() for _ in range(n)]; out = []
    for eps in eps_list:
        errs = {}
        for k, P, idx in idxs:
            o = P[idx]; P[idx] = o + eps; Lp = a3c_loss(net, obs, act, ret, adv, **kw)["loss"]; P[idx] = o - eps; Lm = a3c_loss(net, obs, act, ret, adv, **kw)["loss"]; P[idx] = o
            num = (Lp - Lm) / (2 * eps); errs.setdefault(k, []).append(abs(num - gs[k][idx]) / max(abs(num), abs(gs[k][idx]), FLOOR))
        out.append(float(max(np.median(v) for v in errs.values())))  # worst tensor, so one broken tensor is not averaged away
    return out


def brute_returns(rew, term, trunc, tval, boot, g):
    T, N = rew.shape; R = np.zeros((T, N))
    for t in range(T):
        for i in range(N):
            tot, w = 0.0, 1.0
            for k in range(t, T):
                tot += w * rew[k, i]; w *= g
                if term[k, i]: w = 0.0; break
                if trunc[k, i]: tot += w * tval[k, i]; w = 0.0; break
            else: tot += w * boot[i]
            R[t, i] = tot
    return R


if __name__ == "__main__":
    rng = np.random.default_rng(0); out, ok = {}, True
    for beta in (0.0, 0.01, 0.5):
        net, obs, act, ret, adv = make(1 + int(beta * 10)); kw = dict(beta=beta, cv=0.5)
        res = check(net, obs, act, ret, adv, rng, kw)
        for k, e in res.items():
            out[f"beta{beta}.{k}"] = e
            if np.median(e) >= TOL: ok = False; print("FAIL", beta, k)
        print("beta %.2f: worst tensor median %.2e max %.2e" % (beta, max(np.median(e) for e in res.values()), max(max(e) for e in res.values())))
    for k in sorted(out): print("  %-12s median %.2e max %.2e" % (k, np.median(out[k]), max(out[k])))
    # stop-gradient: adv=None path == frozen adv
    net, obs, act, ret, _ = make(3); kw = dict(beta=0.05, cv=0.5)
    d = a3c_loss(net, obs, act, ret, None, **kw); g1 = net.theta.copy() * 0 + np.concatenate([G.ravel() for G in net.G.values()]); frozen = d["adv"].copy()
    a3c_loss(net, obs, act, ret, frozen, **kw); g2 = np.concatenate([G.ravel() for G in net.G.values()]); sg = float(np.abs(g1 - g2).max())
    print("stop-gradient: max |grad(adv=None) - grad(adv frozen)| = %.2e" % sg); ok &= sg < 1e-14
    # n-step returns vs brute force
    T, N = 9, 4; r = np.random.default_rng(5); rew, boot, tval = r.standard_normal((T, N)), r.standard_normal(N), r.standard_normal((T, N))
    term = (r.random((T, N)) < 0.15).astype(float); trunc = ((r.random((T, N)) < 0.1) & (term == 0)).astype(float)
    Rd = float(np.abs(nstep_returns(rew, term, trunc, tval, boot, 0.97) - brute_returns(rew, term, trunc, tval, boot, 0.97)).max())
    print("n-step return max abs diff vs brute force: %.2e" % Rd); ok &= Rd < 1e-12
    # eps sweep + negative control
    eps_list = [10.0 ** -k for k in np.arange(1, 12.5, 1)]; curves = {}; net, obs, act, ret, adv = make(7, n=32); kw = dict(beta=0.05, cv=0.5)
    for name, bug in (("correct", None), ("bug: entropy grad dropped", "entropy"), ("bug: value->trunk grad cut", "valuetrunk"), ("bug: softmax -p term missing", "softmax")):
        curves[name] = sweep(net, obs, act, ret, adv, kw, eps_list, bug, np.random.default_rng(3)); print("%-30s" % name, " ".join("%.1e" % v for v in curves[name]))
    best = {k: min(v) for k, v in curves.items()}; print("best median rel err:", {k: "%.1e" % v for k, v in best.items()})
    ok &= best["correct"] < TOL and all(best[k] > 100 * best["correct"] and best[k] > 1e-4 for k in best if k != "correct")
    json.dump(dict(per_tensor={k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in out.items()}, stopgrad_max_diff=sg, nstep_max_abs_diff=Rd,
                   eps=eps_list, sweep=curves, passed=bool(ok)), open("logs/gradcheck.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5)); ks = list(out)
    ax[0].barh(ks, [max(np.median(out[k]), 1e-16) for k in ks], color="#2a7f62"); ax[0].set_xscale("log"); ax[0].axvline(TOL, color="#555", ls="--")
    ax[0].set_xlabel("median relative error (log)"); ax[0].set_title("35 A3C loss gradcheck (float64, eps 1e-3, 5-point)"); ax[0].invert_yaxis(); ax[0].tick_params(labelsize=6)
    for k, v in curves.items(): ax[1].loglog(eps_list, np.maximum(v, 1e-16), "o-", label=k)
    ax[1].axhline(TOL, color="#555", ls="--"); ax[1].set_xlabel("finite-difference step eps"); ax[1].set_ylabel("worst-tensor median relative error")
    ax[1].set_title("noise vs bug: V-shape = noise, flat floor = bug"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130)
    print("PASS" if ok else "FAIL"); raise SystemExit(0 if ok else 1)
