"""DQN (Mnih et al 2013, Algorithm 1): replay memory, eps-greedy with linear anneal, RMSProp, y = r + gamma max_a' Q(s', a').
Gymnasium is only the simulator; everything that learns is in nn.py / here."""
import numpy as np
import gymnasium as gym
from nn import td_loss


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


class AtariEnv:
    """Section 4.1 preprocessing: gray, 210x160 -> 110x84, crop 84x84 playing area, frame skip 4, stack 4, uint8 frames.
    Reward clipping is done by the agent loop (sign). No max over the last two frames (that is the 2015 paper)."""

    def __init__(s, game="ALE/Pong-v5", seed=0, skip=4, max_steps=27000):
        import ale_py
        gym.register_envs(ale_py)
        s.env = gym.make(game, frameskip=1, repeat_action_probability=0.0, full_action_space=False)
        s.n_actions = s.env.action_space.n; s.skip, s.seed, s.max_steps = skip, seed, max_steps
        s.first = True
        H, W = 210, 160  # bilinear resize weights to 110 x 84
        s.ri, s.rw = s._axis(H, 110); s.ci, s.cw = s._axis(W, 84)

    @staticmethod
    def _axis(n_in, n_out):
        x = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        i0 = np.clip(np.floor(x).astype(int), 0, n_in - 2); w = np.clip(x - i0, 0, 1).astype(np.float32)
        return i0, w

    def prep(s, rgb):
        g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)  # 210x160
        a = g[s.ri] * (1 - s.rw)[:, None] + g[s.ri + 1] * s.rw[:, None]
        b = a[:, s.ci] * (1 - s.cw) + a[:, s.ci + 1] * s.cw  # 110x84
        return b[18:102].astype(np.uint8)  # crop 84 rows (Pong play field; other games would need another offset)

    def reset(s):
        o, _ = s.env.reset(seed=s.seed if s.first else None); s.first = False
        f = s.prep(o); s.stack = np.stack([f] * 4); s.t = 0
        return s.stack.copy()

    def step(s, a):
        R, done = 0.0, False
        for _ in range(s.skip):
            o, r, term, trunc, _ = s.env.step(a); R += r; s.t += 1
            if term or trunc or s.t >= s.max_steps:
                done = True; break
        s.stack = np.concatenate([s.stack[1:], s.prep(o)[None]])
        return s.stack.copy(), R, done, bool(done and not term)


class VecEnv:
    """Thin CartPole wrapper with the same (obs, reward, done, truncated) interface."""

    def __init__(s, name="CartPole-v1", seed=0):
        s.env = gym.make(name); s.n_actions = s.env.action_space.n; s.seed, s.first = seed, True

    def reset(s):
        o, _ = s.env.reset(seed=s.seed if s.first else None); s.first = False
        return o.astype(np.float32)

    def step(s, a):
        o, r, term, trunc, _ = s.env.step(a)
        return o.astype(np.float32), r, term or trunc, bool(trunc and not term)


def greedy(net, o, scale):
    return net.forward((o[None] * scale).astype(np.float32))[0]
