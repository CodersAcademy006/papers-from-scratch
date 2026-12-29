"""DQN vs Double DQN targets (van Hasselt et al 2015, Eq. 3 vs Eq. 5), replay, env wrapper, and the direct overestimation probe.
Gymnasium is only the simulator; everything that learns is in nn.py / here."""
import numpy as np
import gymnasium as gym


def dqn_target(r, d, gamma, q_tgt_next):
    """Eq. 3: y = r + gamma * max_a Q(s', a; theta^-). Selection and evaluation both use the target net."""
    return r + gamma * (1 - d) * q_tgt_next.max(1)


def double_target(r, d, gamma, q_onl_next, q_tgt_next):
    """Eq. 5: y = r + gamma * Q(s', argmax_a Q(s', a; theta); theta^-). Online net selects, target net evaluates."""
    a_star = q_onl_next.argmax(1)
    return r + gamma * (1 - d) * q_tgt_next[np.arange(len(r)), a_star]


class Replay:
    def __init__(s, cap, shape, dt):
        s.S = np.zeros((cap, *shape), dt); s.S2 = np.zeros((cap, *shape), dt)
        s.A = np.zeros(cap, np.int64); s.R = np.zeros(cap, np.float32); s.D = np.zeros(cap, np.float32)
        s.cap, s.n, s.i = cap, 0, 0

    def add(s, o, a, r, o2, d):
        s.S[s.i], s.A[s.i], s.R[s.i], s.S2[s.i], s.D[s.i] = o, a, r, o2, d
        s.i = (s.i + 1) % s.cap; s.n = min(s.n + 1, s.cap)

    def sample(s, rng, B):
        j = rng.integers(0, s.n, B)
        return s.S[j], s.A[j], s.R[j], s.S2[j], s.D[j]


class Env:
    """Gymnasium classic-control env (CartPole-v1, Acrobot-v1) with (obs, reward, done, truncated) interface.
    Keeps the raw simulator state so a rollout can restart from any visited state."""

    def __init__(s, name, seed=0):
        s.env = gym.make(name); s.n_actions = s.env.action_space.n; s.seed, s.first = seed, True
        s.obs_dim = s.env.observation_space.shape[0]

    def reset(s):
        o, _ = s.env.reset(seed=s.seed if s.first else None); s.first = False
        return o.astype(np.float32)

    def raw(s): return np.array(s.env.unwrapped.state, np.float64)

    def step(s, a):
        o, r, term, trunc, _ = s.env.step(a)
        return o.astype(np.float32), r, term or trunc, bool(trunc and not term)


def policy_states(env, act, n_states, max_eps=3, max_len=500, min_eps=1):
    """Greedy episodes from reset. Returns (obs, raw) of up to n_states visited states, spread evenly over the visited ones."""
    O, Rw = [], []
    for ep in range(max_eps):
        o, d, t = env.reset(), False, 0
        while not d and t < max_len:
            O.append(o); Rw.append(env.raw())
            o, _, d, _ = env.step(act(o)); t += 1
        if len(O) >= n_states and ep + 1 >= min_eps: break
    k = np.unique(np.linspace(0, len(O) - 1, min(n_states, len(O))).astype(int))
    return np.stack([O[i] for i in k]), np.stack([Rw[i] for i in k])


def true_returns(env, act, raw, obs, gamma, horizon=500):
    """Discounted return of the greedy policy started from each saved state (these envs are deterministic after reset,
    so one rollout is the exact value). Terminal ends the sum; the 500-step time limit is ignored (horizon cap only),
    matching how the bootstrap target treats truncation. Residual of the horizon cap is gamma^horizon * V, under 1 here."""
    G = np.zeros(len(raw)); u = env.env.unwrapped
    for i, (st, o) in enumerate(zip(raw, obs)):
        env.reset(); u.state = st.copy(); g, disc = 0.0, 1.0
        if hasattr(u, "steps_beyond_terminated"): u.steps_beyond_terminated = None
        for _ in range(horizon):
            o, r, term, _, _ = env.env.step(act(o))
            g += disc * r; disc *= gamma
            if term: break
            o = o.astype(np.float32)
        G[i] = g
    return G
