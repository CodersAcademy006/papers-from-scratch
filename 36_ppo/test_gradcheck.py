"""float64 central-difference gradcheck of the full PPO loss (surrogate + value + entropy [+ KL]) for the discrete and Gaussian
policies, in clip / noclip / kl modes. rel = |a-n| / max(|a|,|n|,1e-8); pass if median rel < 1e-6 per tensor.
Then the noise-vs-bug sweep: rel error against finite-difference step eps for the correct gradient and for two injected bugs.
A correct gradient gives a V (truncation error ~eps^2 on the right, float64 round-off ~1e-16/eps on the left) that bottoms out
far below 1e-6; a bug gives a floor that does not move with eps. Also GAE vs a brute-force double loop."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nn import ActorCritic, ppo_loss
from ppo import gae

FLOOR, TOL = 1e-8, 1e-6


def make(discrete, seed, n=16):
    r = np.random.default_rng(seed); nobs, nact = 5, (3 if discrete else 2)
    ac = ActorCritic(nobs, nact, discrete, hidden=(12, 12), seed=seed, dt=np.float64, log_std0=-0.3)
    for _, P, _ in ac.params():  # the 0.01 head gain makes the policy near-uniform; add noise so every gradient path is non-trivial
        P += 0.3 * r.standard_normal(P.shape) * (P.ndim > 0)
    obs = r.standard_normal((n, nobs)); out = ac.dist(obs); old = ac.old_params(out)
    # old policy = perturbed copy, so ratios are not 1 and some land outside [0.8, 1.2]
    old = (old[0] + 0.25 * r.standard_normal(old[0].shape), old[1] + 0.1)
    act = ac.sample(old[0], r) if discrete else old[0] + np.exp(old[1]) * r.standard_normal(old[0].shape)
    return ac, obs, act, r.standard_normal(n), r.standard_normal(n) * 2, old


def loss_of(ac, args, kw):
    return ppo_loss(ac, *args, **kw)["loss"]


def check(ac, args, kw, rng, n=10, eps=1e-6):
    obs, act, adv, ret, old = args; olp = ac.logp(old[0], act) if False else None
    ppo_loss(ac, obs, act, adv, ac_old_logp(ac, old, act), old, ret, **kw)
    res = {}
    for k, P, G in ac.params():
        G = G.copy(); errs = []
        for _ in range(n):
            idx = tuple(rng.integers(0, s) for s in P.shape); o = P[idx]
            P[idx] = o + eps; Lp = ppo_loss(ac, obs, act, adv, ac_old_logp(ac, old, act), old, ret, **kw)["loss"]
            P[idx] = o - eps; Lm = ppo_loss(ac, obs, act, adv, ac_old_logp(ac, old, act), old, ret, **kw)["loss"]; P[idx] = o
            num = (Lp - Lm) / (2 * eps); an = G[idx]
            errs.append(abs(num - an) / max(abs(num), abs(an), FLOOR))
        res[k] = errs
    return res


def ac_old_logp(ac, old, act):
    """log pi_old(a|s) from the stored old policy params (constant wrt the parameters being checked)."""
    if ac.discrete:
        z = old[0] - old[0].max(1, keepdims=True); return z[np.arange(len(act)), act] - np.log(np.exp(z).sum(1))
    std = np.exp(old[1]); return (-0.5 * ((act - old[0]) / std) ** 2 - old[1] - 0.5 * np.log(2 * np.pi)).sum(1)


def sweep(ac, args, kw, rng, eps_list, bug=None, n=14):
    obs, act, adv, ret, old = args; olp = ac_old_logp(ac, old, act); out = []
    kwb = dict(kw, bug=bug); ppo_loss(ac, obs, act, adv, olp, old, ret, **kwb)
    gs = {k: G.copy() for k, _, G in ac.params()}
    idxs = [(k, P, tuple(rng.integers(0, s) for s in P.shape)) for k, P, _ in ac.params() for _ in range(max(1, n // len(ac.params()) + 1))]
    for eps in eps_list:
        errs = {}
        for k, P, idx in idxs:
            o = P[idx]; P[idx] = o + eps; Lp = ppo_loss(ac, obs, act, adv, olp, old, ret, **kw)["loss"]  # numerical side is always the true loss
            P[idx] = o - eps; Lm = ppo_loss(ac, obs, act, adv, olp, old, ret, **kw)["loss"]; P[idx] = o
            num = (Lp - Lm) / (2 * eps); an = gs[k][idx]; errs.setdefault(k, []).append(abs(num - an) / max(abs(num), abs(an), FLOOR))
        out.append(float(max(np.median(v) for v in errs.values())))  # worst tensor, so a bug in one tensor is not hidden by the others
    return out


def brute_gae(rew, val, last, term, trunc, tval, g, l):
    T, N = rew.shape; A = np.zeros((T, N))
    for t in range(T):
        for i in range(N):
            tot, w = 0.0, 1.0
            for k in range(t, T):
                v1 = tval[k, i] if trunc[k, i] else (last[i] if k == T - 1 else val[k + 1, i])
                v1 = 0.0 if term[k, i] else v1
                tot += w * (rew[k, i] + g * v1 - val[k, i]); w *= g * l
                if term[k, i] or trunc[k, i]: break
            A[t, i] = tot
    return A


if __name__ == "__main__":
    rng = np.random.default_rng(0); out = {}; ok = True
    for discrete in (True, False):
        for mode in ("clip", "noclip", "kl"):
            ac, obs, act, adv, ret, old = make(discrete, 1 + discrete)
            olp = ac_old_logp(ac, old, act); r = np.exp(ac.logp(ac.dist(obs), act) - olp)
            kw = dict(mode=mode, eps=0.2, beta=0.7, c1=0.5, c2=0.01)
            res = check(ac, (obs, act, adv, ret, old), kw, rng)
            nm = f"{'disc' if discrete else 'gauss'}-{mode}"
            print(f"{nm}: ratio range [{r.min():.2f},{r.max():.2f}], clipped {(np.abs(r - 1) > .2).mean():.2f}")
            for k, e in res.items():
                out[f"{nm}.{k}"] = e; print("  %-22s median %.2e max %.2e" % (k, np.median(e), max(e)))
                if np.median(e) >= TOL: ok = False; print("  FAIL", nm, k)
    # GAE vs brute force, with terminals and truncations
    T, N = 12, 3; r = np.random.default_rng(5)
    rew, val, last = r.standard_normal((T, N)), r.standard_normal((T, N)), r.standard_normal(N)
    term = (r.random((T, N)) < 0.15).astype(float); trunc = ((r.random((T, N)) < 0.1) & (term == 0)).astype(float); tval = r.standard_normal((T, N))
    A, _ = gae(rew, val, last, term, trunc, tval, 0.99, 0.95); Ab = brute_gae(rew, val, last, term, trunc, tval, 0.99, 0.95)
    gae_err = float(np.abs(A - Ab).max()); print("GAE max abs diff vs brute force: %.2e" % gae_err); ok &= gae_err < 1e-12
    # noise vs bug: error against finite-difference step
    eps_list = [10.0 ** -k for k in np.arange(1, 12.5, 1)]; curves = {}
    ac, obs, act, adv, ret, old = make(False, 7, n=24); kw = dict(mode="clip", eps=0.2, beta=0.7, c1=0.5, c2=0.05)
    for name, bug in (("correct", None), ("bug: clip mask ignored", "clipmask"), ("bug: entropy grad dropped", "entropy")):
        curves[name] = sweep(ac, (obs, act, adv, ret, old), kw, np.random.default_rng(3), eps_list, bug)
        print("%-28s" % name, " ".join("%.1e" % v for v in curves[name]))
    best = {k: min(v) for k, v in curves.items()}; print("best median rel err:", {k: "%.1e" % v for k, v in best.items()})
    ok &= best["correct"] < TOL and all(best[k] > 100 * best["correct"] and best[k] > 1e-4 for k in best if k != "correct")
    json.dump(dict(per_tensor={k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in out.items()}, gae_max_abs_diff=gae_err,
                   eps=eps_list, sweep=curves, passed=bool(ok)), open("logs/gradcheck.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5)); ks = list(out)
    ax[0].barh(ks, [max(np.median(out[k]), 1e-16) for k in ks], color="#2a7f62"); ax[0].set_xscale("log"); ax[0].axvline(TOL, color="#555", ls="--")
    ax[0].set_xlabel("median relative error (log)"); ax[0].set_title("36 PPO gradcheck (float64, eps 1e-6)"); ax[0].invert_yaxis(); ax[0].tick_params(labelsize=5)
    for k, v in curves.items(): ax[1].loglog(eps_list, np.maximum(v, 1e-16), "o-", label=k)
    ax[1].axhline(TOL, color="#555", ls="--"); ax[1].set_xlabel("finite-difference step eps"); ax[1].set_ylabel("worst-tensor median relative error")
    ax[1].set_title("noise vs bug: V-shape = noise, flat floor = bug"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130)
    print("PASS" if ok else "FAIL"); raise SystemExit(0 if ok else 1)
