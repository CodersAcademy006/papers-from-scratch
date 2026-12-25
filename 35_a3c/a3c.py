"""A3C / A2C pieces in numpy with hand-written backward (Mnih et al. 2016, arXiv 1602.01783, Alg. S3 + Sec. 4).
Net: shared tanh trunk, softmax policy head, linear value head ("non-output layers shared"), ALL parameters in one flat float64 vector so the
shared-memory copy is one RawArray. Loss (to minimise, advantage is a constant / stop-gradient):
  L = -mean(log pi(a|s) * A) + cv * mean((R - V)^2) - beta * mean(H[pi(.|s)]),  A = R - V,  R = n-step bootstrapped return.
gymnasium is only the simulator."""
import time
import numpy as np


def ortho(rng, nin, nout, gain):
    a = rng.standard_normal((max(nin, nout), min(nin, nout)))
    q, r = np.linalg.qr(a); q = q * np.sign(np.diag(r))
    return gain * (q if nin >= nout else q.T)[:nin, :nout]


def layout(nobs, nact, H):
    return [("W0", (nobs, H)), ("b0", (H,)), ("W1", (H, H)), ("b1", (H,)), ("Wp", (H, nact)), ("bp", (nact,)), ("Wv", (H, 1)), ("bv", (1,))]


def nparams(nobs, nact, H=64): return sum(int(np.prod(s)) for _, s in layout(nobs, nact, H))


def init_theta(nobs, nact, H=64, seed=0, pi_gain=0.01):
    r = np.random.default_rng(seed); parts = []
    for n, s in layout(nobs, nact, H):
        gain = {"W0": 2 ** .5, "W1": 2 ** .5, "Wp": pi_gain, "Wv": 1.0}.get(n)
        parts.append(ortho(r, *s, gain).ravel() if gain is not None else np.zeros(s).ravel())
    return np.concatenate(parts)


class Net:
    """theta, g: flat float64 arrays (theta may live in shared memory); tensors are reshaped views."""

    def __init__(s, nobs, nact, theta, g, H=64):
        s.nobs, s.nact, s.H, s.theta, s.g = nobs, nact, H, theta, g; s.P, s.G = {}, {}; i = 0
        for n, sh in layout(nobs, nact, H):
            k = int(np.prod(sh)); s.P[n] = theta[i:i + k].reshape(sh); s.G[n] = g[i:i + k].reshape(sh); i += k

    def forward(s, x):
        P = s.P; s.x = x; s.h1 = np.tanh(x @ P["W0"] + P["b0"]); s.h2 = np.tanh(s.h1 @ P["W1"] + P["b1"])
        return s.h2 @ P["Wp"] + P["bp"], (s.h2 @ P["Wv"] + P["bv"])[:, 0]

    def backward(s, dlogit, dv, bug=None):
        P, G = s.P, s.G
        G["Wp"][:] = s.h2.T @ dlogit; G["bp"][:] = dlogit.sum(0); G["Wv"][:] = s.h2.T @ dv[:, None]; G["bv"][:] = dv.sum(0)
        dh2 = dlogit @ P["Wp"].T + (0 if bug == "valuetrunk" else dv[:, None] @ P["Wv"].T)  # bug: value head does not train the trunk
        dz2 = dh2 * (1 - s.h2 ** 2); G["W1"][:] = s.h1.T @ dz2; G["b1"][:] = dz2.sum(0)
        dz1 = (dz2 @ P["W1"].T) * (1 - s.h1 ** 2); G["W0"][:] = s.x.T @ dz1; G["b0"][:] = dz1.sum(0)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def a3c_loss(net, obs, act, ret, adv=None, beta=0.01, cv=0.5, bug=None, adv_norm=False):
    """Writes the gradient into net.g and returns diagnostics. adv=None -> A = R - V(s) treated as a constant (the A3C semantics);
    gradcheck passes a fixed adv so the numerical loss has the same constant. bug: injected defect for the eps-sweep negative control
    ('entropy' drops dH/dtheta, 'valuetrunk' cuts value->trunk gradient, 'softmax' forgets the -p term of dlogp/dz)."""
    N = len(act); z, v = net.forward(obs); p = softmax(z); lg = np.log(p + 1e-300); ent = -(p * lg).sum(1)
    if adv is None: adv = ret - v
    if adv_norm: adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # optional (off for CartPole): per-segment standardisation, still a constant
    onehot = np.zeros_like(p); onehot[np.arange(N), act] = 1
    logp = lg[np.arange(N), act]
    dz = -(adv / N)[:, None] * (onehot if bug == "softmax" else onehot - p)
    if bug != "entropy": dz += beta * (p * (lg + ent[:, None])) / N  # d(-beta H)/dz = beta p (log p + H)
    dv = (2 * cv / N) * (v - ret)
    net.backward(dz, dv, bug)
    return dict(loss=float(-(logp * adv).mean() + cv * ((ret - v) ** 2).mean() - beta * ent.mean()), pg=float(-(logp * adv).mean()),
                vloss=float(((ret - v) ** 2).mean()), ent=float(ent.mean()), v=v, adv=adv)


def nstep_returns(rew, term, trunc, tval, boot, gamma):
    """(T,N) arrays, boot (N,) = V(s_T). R_t = r_t + gamma * nxt, nxt = 0 if terminal, V(true last obs) if time-limit truncation, else R_{t+1}."""
    R = np.zeros_like(rew); nxt = boot
    for t in reversed(range(len(rew))):
        nv = np.where(trunc[t] > 0, tval[t], nxt) * (1 - term[t]); R[t] = rew[t] + gamma * nv; nxt = R[t]
    return R


def sample(p, rng): return (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)


def obs_scale(name, n=3000):
    """per-dimension std of observations under a uniform-random policy (fixed seed, identical in every process): inputs of order 1 for the tanh net.
    Replaces running observation normalisation, which would need shared statistics across workers."""
    import gymnasium as gym
    e = gym.make(name); o, _ = e.reset(seed=12345); e.action_space.seed(12345); X = []
    for _ in range(n):
        X.append(o); o, _, te, tr, _ = e.step(e.action_space.sample())
        if te or tr: o, _ = e.reset()
    return np.maximum(np.std(X, 0), 1e-2)


class Roll:
    """n envs stepped in lockstep with auto-reset (n=1 for an async worker). collect() returns a T-step segment."""

    def __init__(s, name, n, seed):
        import gymnasium as gym
        s.envs = [gym.make(name) for _ in range(n)]; s.n = n
        s.nobs = int(s.envs[0].observation_space.shape[0]); s.nact = int(s.envs[0].action_space.n)
        s.scale = obs_scale(name)
        s.obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(s.envs)]).astype(np.float64) / s.scale
        s.epR, s.epL = np.zeros(n), np.zeros(n, int)

    def collect(s, net, T, rng):
        n = s.n; O = np.zeros((T, n, s.nobs)); A = np.zeros((T, n), np.int64); R = np.zeros((T, n)); TE = np.zeros((T, n)); TR = np.zeros((T, n))
        TV = np.zeros((T, n)); done = []
        for t in range(T):
            O[t] = s.obs; z, _ = net.forward(s.obs); a = sample(softmax(z), rng); A[t] = a; nxt = []
            for i, e in enumerate(s.envs):
                o, r, te, tr, _ = e.step(int(a[i])); o = o / s.scale; R[t, i], TE[t, i] = r, te; TR[t, i] = tr and not te; s.epR[i] += r; s.epL[i] += 1
                if tr and not te: TV[t, i] = net.forward(o[None])[1][0]  # bootstrap through a time-limit cut
                if te or tr: done.append((s.epR[i], s.epL[i])); s.epR[i], s.epL[i] = 0, 0; o = e.reset()[0] / s.scale
                nxt.append(o)
            s.obs = np.stack(nxt).astype(np.float64)
        return O, A, R, TE, TR, TV, net.forward(s.obs)[1], done


def grad_step(net, roll, T, gamma, beta, cv, rng, adv_norm=False, trunc_terminal=False):
    """one segment -> gradient in net.g. returns diagnostics + finished episodes."""
    O, A, R, TE, TR, TV, boot, done = roll.collect(net, T, rng)
    if trunc_terminal: TE, TR = np.maximum(TE, TR), TR * 0  # 2016-style: a time-limit cut is a terminal state
    ret = nstep_returns(R, TE, TR, TV, boot, gamma)
    d = a3c_loss(net, O.reshape(-1, roll.nobs), A.ravel(), ret.ravel(), None, beta, cv, None, adv_norm)
    ev = 1 - np.var(ret.ravel() - d["v"]) / (np.var(ret.ravel()) + 1e-12)
    return dict(ent=d["ent"], vloss=d["vloss"], pg=d["pg"], adv_mean=float(d["adv"].mean()), adv_std=float(d["adv"].std()),
                v_mean=float(d["v"].mean()), ev=float(ev), steps=T * roll.n), done


def rmsprop(theta, gsq, delta, lr, alpha=0.99, eps=1e-5):
    """Paper Eq. S2/S3: g = alpha g + (1-alpha) delta^2 ; theta -= lr delta / sqrt(g + eps). theta, gsq may be shared memory: no lock,
    so concurrent workers can overwrite each other's read-modify-write (Hogwild). Returns relative size of the step."""
    g = alpha * gsq + (1 - alpha) * delta * delta; gsq[:] = g; step = lr * delta / np.sqrt(g + eps); theta[:] -= step
    return float(np.linalg.norm(step) / (np.linalg.norm(theta) + 1e-12))


def greedy_eval(name, theta, nobs, nact, n, seed, cap=500):
    import gymnasium as gym
    e = gym.make(name); sc = obs_scale(name); net = Net(nobs, nact, theta.copy(), np.zeros_like(theta)); out = []
    for k in range(n):
        o, _ = e.reset(seed=seed + k); R, d, c = 0.0, False, 0
        while not d and c < cap:
            o, r, te, tr, _ = e.step(int(net.forward((o / sc)[None].astype(np.float64))[0][0].argmax())); R += r; d = te or tr; c += 1
        out.append(R)
    return out


def first_hit(eps, thr, win=50):
    """eps: array (M,4) [global_step, wall_s, return, length] in finish order. First episode where the mean of the last `win` returns >= thr."""
    if len(eps) < win: return None
    c = np.convolve(eps[:, 2], np.ones(win) / win, "valid"); i = np.nonzero(c >= thr)[0]
    return None if len(i) == 0 else dict(step=float(eps[i[0] + win - 1, 0]), wall_s=float(eps[i[0] + win - 1, 1]), episode=int(i[0] + win))
