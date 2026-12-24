"""PPO pieces: vectorised env wrapper (gymnasium is only the simulator), GAE (Eq. 11-12), observation normaliser."""
import numpy as np


class Envs:
    """N copies stepped in a python loop with auto-reset. On time-limit truncation the true last obs is returned in `fin`
    so the caller can bootstrap with V(fin) instead of treating the cut as a terminal."""

    def __init__(s, name, n, seed):
        import gymnasium as gym  # lazy: gradcheck and GAE tests need no simulator
        s.envs = [gym.make(name) for _ in range(n)]; s.n = n; sp = s.envs[0].action_space
        s.discrete = isinstance(sp, gym.spaces.Discrete)
        s.nact = int(sp.n) if s.discrete else int(sp.shape[0]); s.nobs = int(s.envs[0].observation_space.shape[0])
        s.lo, s.hi = (None, None) if s.discrete else (sp.low, sp.high)
        s.obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(s.envs)]).astype(np.float64)
        s.ep_R, s.ep_L = np.zeros(n), np.zeros(n, int)

    def step(s, act):
        o2, rew, term, trunc, fin, done_R, done_L = [], np.zeros(s.n), np.zeros(s.n), np.zeros(s.n), np.zeros_like(s.obs), [], []
        for i, e in enumerate(s.envs):
            a = int(act[i]) if s.discrete else np.clip(act[i], s.lo, s.hi).astype(np.float32)
            o, r, te, tr, _ = e.step(a); rew[i], term[i], trunc[i] = r, te, tr
            s.ep_R[i] += r; s.ep_L[i] += 1; fin[i] = o
            if te or tr:
                done_R.append(s.ep_R[i]); done_L.append(s.ep_L[i]); s.ep_R[i], s.ep_L[i] = 0, 0; o = e.reset()[0]
            o2.append(o)
        s.obs = np.stack(o2).astype(np.float64)
        return rew, term, trunc, fin, done_R, done_L


class RunNorm:
    """running mean/std of observations (Welford batch update); identity when off."""

    def __init__(s, n, on): s.on, s.m, s.v, s.c = on, np.zeros(n), np.ones(n), 1e-4

    def update(s, x):
        if not s.on: return
        bm, bv, bc = x.mean(0), x.var(0), len(x); d = bm - s.m; tot = s.c + bc
        s.m = s.m + d * bc / tot; s.v = (s.v * s.c + bv * bc + d ** 2 * s.c * bc / tot) / tot; s.c = tot

    def __call__(s, x): return np.clip((x - s.m) / np.sqrt(s.v + 1e-8), -10, 10) if s.on else x


def gae(rew, val, last_val, term, trunc, trunc_val, gamma, lam):
    """All (T,N) except last_val (N,) = V(s_T). delta_t = r_t + gamma V(s_{t+1}) - V(s_t) (Eq. 12), A_t = sum (gamma lam)^k delta_{t+k} (Eq. 11).
    Terminal: V(s_{t+1}) = 0 and the sum stops. Truncated (time limit): V(s_{t+1}) = trunc_val (value of the true last obs), the sum stops.
    Returns advantages and value targets (adv + val)."""
    T = len(rew); adv = np.zeros_like(rew); nxt = last_val; run = np.zeros_like(last_val)
    for t in reversed(range(T)):
        nv = np.where(trunc[t] > 0, trunc_val[t], nxt) * (1 - term[t])
        delta = rew[t] + gamma * nv - val[t]
        run = delta + gamma * lam * (1 - np.maximum(term[t], trunc[t])) * run
        adv[t] = run; nxt = val[t]
    return adv, adv + val
