"""Bias and variance of GAE(gamma, lambda) as an advantage estimator, measured against Monte-Carlo rollouts.

Setup (CartPole-v1, real gymnasium physics, state set back with env.unwrapped.state):
 - pi: a short-trained policy (stop at mean episode length >= target_len) so episodes end well inside horizon H.
 - For gamma in the sweep: value net V fitted to discounted returns of pi at two qualities, "rough" (few Adam steps) and "fitted".
 - For S sampled states s and both actions a: K continuation rollouts (a first, then pi). On each rollout
   A_hat_k(s,a;gamma,lam) = sum_l (gamma*lam)^l delta_l with the value net V. Over the K rollouts we get the mean and the
   variance of the ESTIMATOR at fixed (s,a).
 - Reference: Q_ref(s,a) = mean of K_ref independent discounted returns (no bootstrap), A_ref = Q_ref(s,a) - sum_b pi(b|s) Q_ref(s,b).
 - bias(s,a) = mean_k A_hat - A_ref. Also the action-centred bias (subtract the pi-weighted mean over actions): any error that is
   a function of s only drops out of the policy gradient, so that is the bias that matters. Squared biases are corrected for the
   sampling noise of both means (Var/K and Var_ref/K_ref), clipped at 0, and the uncorrected value is stored too."""
import json, os, sys, time
import numpy as np
from gae import MLP, Adam, softmax, value_loss, train, collect

LAMS = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
GAMMAS = [0.96, 0.99, 0.995]
_ENVS = []  # reusable unwrapped CartPole envs (no 500-step TimeLimit; the horizon H is ours)


def batched_rollouts(pi, rng, s0, a0, K, H):
    """K rollouts from CartPole state s0, first action a0, then sample from pi. Returns r (K,H), states (K,H+1,4), term (K,H),
    alive (K,H) mask of valid steps. Rollouts that hit H steps are NOT terminal (bootstrapped by V)."""
    import gymnasium as gym
    while len(_ENVS) < K:
        _ENVS.append(gym.make("CartPole-v1").unwrapped)
    envs = _ENVS[:K]
    for e in envs:
        e.reset(seed=int(rng.integers(1 << 30)))
        e.state = np.array(s0, dtype=np.float64)
    R = np.zeros((K, H)); S = np.zeros((K, H + 1, 4)); TM = np.zeros((K, H)); ALIVE = np.zeros((K, H))
    obs = np.tile(np.asarray(s0, dtype=np.float64), (K, 1)); S[:, 0] = obs
    live = np.ones(K, bool)
    for t in range(H):
        if t == 0:
            act = np.full(K, a0)
        else:
            p = softmax(pi.forward(obs)); act = np.minimum((np.cumsum(p, 1) < rng.random((K, 1))).sum(1), p.shape[1] - 1)
        for k in np.nonzero(live)[0]:
            o, r, term, _, _ = envs[k].step(int(act[k]))
            ALIVE[k, t] = 1; R[k, t] = r; TM[k, t] = term; obs[k] = o; S[k, t + 1] = o
            if term:
                live[k] = False
        if not live.any():
            break
    return R, S, TM, ALIVE


def gae_first_step(R, S, TM, ALIVE, V, gamma, lams):
    """A_hat at t=0 of each rollout for every lambda: sum_l (gamma lam)^l delta_l (delta masked past the episode end)."""
    K, H = R.shape
    Vs = V(S.reshape(-1, 4)).reshape(K, H + 1)
    delta = (R + gamma * Vs[:, 1:] * (1 - TM) - Vs[:, :-1]) * ALIVE
    return np.stack([delta @ (gamma * lam) ** np.arange(H) for lam in lams], 1)  # (K, n_lams)


def disc_return(R, gamma):
    return R @ gamma ** np.arange(R.shape[1])


def fit_value(pi, rng, gamma, steps, n_steps=4000, lr=1e-2, hidden=32):
    """Value net fitted to the discounted Monte-Carlo return of pi (plain regression, no bootstrapping)."""
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    vf = MLP([4, hidden, hidden, 1], rng); opt = Adam(vf.params(), lr); vscale = 1.0 / (1 - gamma)
    st = {"obs": np.asarray(env.reset(seed=int(rng.integers(1 << 30)))[0], dtype=np.float64), "ep_ret": 0.0, "ep_len": 0}
    O, A, R, TM, END, NO, _, _ = collect(env, pi, rng, n_steps, st)
    G = np.zeros(len(R)); acc = 0.0
    for t in range(len(R) - 1, -1, -1):  # discounted return, bootstrapped by 0 only at termination; batch edge/truncation: tail dropped
        acc = R[t] + gamma * acc * (1 - END[t]); G[t] = acc
    for _ in range(steps):
        lv, dv = value_loss(vf.forward(O), G, vscale); opt.step(vf.backward(dv))
    err = float(np.sqrt(np.mean((vf.forward(O)[:, 0] * vscale - G) ** 2)))
    return (lambda X: vf.forward(X)[:, 0] * vscale), err, float(G.std())


def run_study(seed=0, n_states=100, K=40, K_ref=80, H=250, target_len=45, rough_steps=15, fit_steps=600, gammas=GAMMAS, lams=LAMS,
              log=None, outdir="logs", tag="local", deadline=None):
    rng = np.random.default_rng(seed)
    # 1) short-trained policy
    pi = None
    for iters in [6, 10, 15, 22, 30]:
        Htr, pi, _ = train("CartPole-v1", 0.99, 0.95, seed, iters, 2000)
        if np.nanmean(Htr["ep_len_mean"][-2:]) >= target_len:
            break
    policy_len = float(np.nanmean(Htr["ep_len_mean"][-2:]))
    # 2) states from pi
    import gymnasium as gym
    env = gym.make("CartPole-v1"); st = {"obs": np.asarray(env.reset(seed=seed + 7)[0], dtype=np.float64), "ep_ret": 0.0, "ep_len": 0}
    O, _, _, _, _, _, _, _ = collect(env, pi, rng, 20 * n_states, st)
    states = O[rng.choice(len(O), n_states, replace=False)]
    # 3) rollouts per (state, action): K for the estimator, K_ref independent for the reference (values do not enter either)
    t0 = time.time()
    store = []
    for i, s in enumerate(states):
        if deadline is not None and time.time() > deadline:
            states = states[:i]; break
        per_a = {}
        for a in (0, 1):
            per_a[a] = (batched_rollouts(pi, rng, s, a, K, H), batched_rollouts(pi, rng, s, a, K_ref, H)[0])
        store.append(per_a)
    n_states = len(store)
    trunc_frac = float(np.mean([1.0 - ro[0][2].sum(1).clip(0, 1).mean() for per_a in store for ro in per_a.values()]))  # rollouts that never terminated within H
    P = softmax(pi.forward(states))  # (S,2) policy probabilities
    results = []
    for gamma in gammas:
        for quality, steps in [("rough", rough_steps), ("fitted", fit_steps)]:
            V, v_rmse, g_std = fit_value(pi, rng, gamma, steps)
            # reference
            Qref = np.zeros((n_states, 2)); Qref_var = np.zeros((n_states, 2))
            est = np.zeros((n_states, 2, len(lams))); est_var = np.zeros((n_states, 2, len(lams)))
            for i, per_a in enumerate(store):
                for a in (0, 1):
                    (R, S, TM, AL), Rr = per_a[a]
                    G = disc_return(Rr, gamma); Qref[i, a] = G.mean(); Qref_var[i, a] = G.var(ddof=1) / len(G)
                    Ahat = gae_first_step(R, S, TM, AL, V, gamma, lams)
                    est[i, a] = Ahat.mean(0); est_var[i, a] = Ahat.var(0, ddof=1)
            Aref = Qref - (P * Qref).sum(1, keepdims=True)
            Aref_var = Qref_var + ((P ** 2) * Qref_var).sum(1, keepdims=True)  # noise of the baseline term, approx independent
            for j, lam in enumerate(lams):
                bias = est[:, :, j] - Aref
                cen = est[:, :, j] - (P * est[:, :, j]).sum(1, keepdims=True) - Aref
                noise = est_var[:, :, j] / K + Aref_var
                b2_raw = float((bias ** 2).mean()); c2_raw = float((cen ** 2).mean())
                b2 = max(0.0, float((bias ** 2 - noise).mean())); c2 = max(0.0, float((cen ** 2 - noise).mean()))
                var = float(est_var[:, :, j].mean())
                results.append(dict(gamma=gamma, lam=lam, quality=quality, bias_sq=b2, bias_sq_raw=b2_raw, bias_rms=b2 ** 0.5,
                                    cbias_sq=c2, cbias_sq_raw=c2_raw, cbias_rms=c2 ** 0.5, variance=var, std=var ** 0.5,
                                    rmse=(c2 + var) ** 0.5, rmse_raw=(c2_raw + var) ** 0.5, mean_est_sd_noise=float(np.sqrt((est_var[:, :, j] / K).mean())),
                                    value_rmse=v_rmse, return_std=g_std, aref_std=float(Aref.std())))
                if log:
                    log(results[-1])
    meta = dict(seed=seed, n_states=n_states, K=K, K_ref=K_ref, H=H, policy_mean_len=policy_len, frac_rollouts_hitting_H=trunc_frac,
                aref_abs_mean=float(np.abs(Aref).mean()), wall_sec=time.time() - t0)
    os.makedirs(outdir, exist_ok=True)
    json.dump(dict(meta=meta, results=results), open(f"{outdir}/{tag}_estimator_study.json", "w"), indent=1)
    return meta, results


if __name__ == "__main__":
    t = time.time()
    m, r = run_study(**{"n_states": 12, "K": 12, "K_ref": 20, "H": 150, "fit_steps": 100, "gammas": [0.99], "tag": "t"} if "--tiny" in sys.argv else {})
    print(m, time.time() - t)
