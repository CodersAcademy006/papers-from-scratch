"""Generalized Advantage Estimation (Schulman et al. 2015, arXiv:1506.02438) from scratch in numpy.
Hand-written backward for the policy and value MLPs, Adam, GAE three ways (recursion, direct sum of Eq. 16,
k-step mixture of Eq. 11-16), and a vanilla policy gradient loop with no trust region."""
import time
import numpy as np


# ---------------------------------------------------------------- GAE (paper Eq. 16)
def td_residual(r, v, v_next, term, gamma):
    """delta_t = r_t + gamma V(s_{t+1}) - V(s_t); V of a terminal state is 0 (term=1 kills the bootstrap)."""
    return r + gamma * v_next * (1.0 - term) - v


def gae_recursion(delta, end, gamma, lam):
    """A_t = delta_t + gamma*lam*A_{t+1}, restarted at every episode end (end=1 on the last step of an episode)."""
    A = np.zeros_like(delta)
    acc = 0.0
    for t in range(len(delta) - 1, -1, -1):
        acc = delta[t] + gamma * lam * (1.0 - end[t]) * acc
        A[t] = acc
    return A


def gae_direct(delta, end, gamma, lam):
    """A_t = sum_l (gamma*lam)^l delta_{t+l}, summed explicitly until the episode ends (Eq. 16)."""
    T = len(delta)
    A = np.zeros(T)
    for t in range(T):
        s, w = 0.0, 1.0
        for l in range(T - t):
            s += w * delta[t + l]
            w *= gamma * lam
            if end[t + l]:
                break
        A[t] = s
    return A


def gae_kstep(delta, end, gamma, lam):
    """Definition before the simplification: (1-lam) sum_k lam^(k-1) A^(k), A^(k) = sum_{l<k} gamma^l delta_{t+l}
    (Eq. 14). Past the episode end the k-step terms stop changing, so the leftover weight lam^(K-1) goes on A^(K)."""
    T = len(delta)
    A = np.zeros(T)
    for t in range(T):
        K = 1
        while t + K - 1 < T - 1 and not end[t + K - 1]:
            K += 1
        ak = np.cumsum(gamma ** np.arange(K) * delta[t:t + K])  # A^(1..K)
        w = (1.0 - lam) * lam ** np.arange(K - 1)
        A[t] = np.dot(w, ak[:K - 1]) + lam ** (K - 1) * ak[K - 1]
    return A


# ---------------------------------------------------------------- MLP with manual backward
class MLP:
    """tanh hidden layers, linear output. forward caches activations, backward returns grads in params() order."""

    def __init__(self, sizes, rng, out_gain=1.0):
        self.W, self.b = [], []
        for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
            g = out_gain if i == len(sizes) - 2 else 1.0
            self.W.append(rng.standard_normal((m, n)) * np.sqrt(1.0 / m) * g)
            self.b.append(np.zeros(n))

    def params(self):
        return [p for wb in zip(self.W, self.b) for p in wb]

    def forward(self, x):
        self.h = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.h[-1] @ W + b
            self.h.append(z if i == len(self.W) - 1 else np.tanh(z))
        return self.h[-1]

    def backward(self, dout):
        out = [None] * (2 * len(self.W))
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            out[2 * i], out[2 * i + 1] = self.h[i].T @ d, d.sum(0)  # dW_i, db_i
            if i > 0:
                d = (d @ self.W[i].T) * (1.0 - self.h[i] ** 2)
        return out


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


# ---------------------------------------------------------------- losses (advantages and targets are constants)
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def policy_loss(logits, act, adv):
    """L = -mean_t A_t log pi(a_t|s_t). Returns loss, dlogits, entropy (metric only)."""
    N = len(act)
    p = softmax(logits)
    logp = np.log(p[np.arange(N), act] + 1e-300)
    onehot = np.zeros_like(p); onehot[np.arange(N), act] = 1.0
    dlogits = -(adv[:, None] / N) * (onehot - p)
    ent = float(-(p * np.log(p + 1e-300)).sum(1).mean())
    return float(-(adv * logp).mean()), dlogits, ent


def value_loss(out, target, vscale):
    """V = vscale*out; L = 0.5 mean ((V - target)/vscale)^2 (scaled so the loss is O(1) for any gamma)."""
    N = len(target)
    diff = out[:, 0] - target / vscale
    return float(0.5 * (diff ** 2).mean()), (diff / N)[:, None]


def total_loss_and_grads(pi, vf, obs, act, adv, vtarget, vscale, c_v=0.5):
    """One scalar L = L_pi + c_v L_v and its gradients w.r.t. every parameter of both nets (used by gradcheck)."""
    lp, dl, _ = policy_loss(pi.forward(obs), act, adv)
    lv, dv = value_loss(vf.forward(obs), vtarget, vscale)
    return lp + c_v * lv, pi.backward(dl), vf.backward(c_v * dv)


# ---------------------------------------------------------------- rollouts and training
def collect(env, pi, rng, n_steps, state):
    """Collect n_steps transitions continuing across episodes. state = dict(obs, ep_ret, ep_len) persists between calls."""
    O, A, R, TM, END, NO, rets, lens = [], [], [], [], [], [], [], []
    obs = state["obs"]
    for _ in range(n_steps):
        p = softmax(pi.forward(obs[None]))[0]
        a = min(int(np.searchsorted(np.cumsum(p), rng.random())), len(p) - 1)
        nobs, r, term, trunc, _ = env.step(a)
        nobs = np.asarray(nobs, dtype=np.float64)
        O.append(obs); A.append(a); R.append(r); TM.append(float(term)); END.append(float(term or trunc)); NO.append(nobs)
        state["ep_ret"] += r; state["ep_len"] += 1
        if term or trunc:
            rets.append(state["ep_ret"]); lens.append(state["ep_len"])
            state["ep_ret"], state["ep_len"] = 0.0, 0
            obs = np.asarray(env.reset()[0], dtype=np.float64)
        else:
            obs = nobs
    state["obs"] = obs
    END[-1] = 1.0  # cut the advantage recursion at the batch edge (bootstrapped through V(next_obs) in delta)
    return (np.array(O), np.array(A), np.array(R), np.array(TM), np.array(END), np.array(NO), rets, lens)


def train(env_name, gamma, lam, seed, iters, batch_steps, lr_pi=1e-2, lr_v=1e-2, v_steps=10, hidden=32,
          adv_norm=True, log=None, deadline=None):
    """Vanilla policy gradient with GAE(gamma, lam), Adam steps, no trust region, no entropy bonus. Returns history dict."""
    import gymnasium as gym
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)
    nobs, nact = env.observation_space.shape[0], env.action_space.n
    pi = MLP([nobs, hidden, hidden, nact], rng, out_gain=0.01)
    vf = MLP([nobs, hidden, hidden, 1], rng)
    opt_pi, opt_v = Adam(pi.params(), lr_pi), Adam(vf.params(), lr_v)
    vscale = 1.0 / (1.0 - gamma)
    state = {"obs": np.asarray(env.reset(seed=seed)[0], dtype=np.float64), "ep_ret": 0.0, "ep_len": 0}
    H = {k: [] for k in ["iter", "env_steps", "ep_return_mean", "ep_return_max", "ep_len_mean", "n_episodes", "pi_loss",
                         "v_loss", "entropy", "adv_raw_mean", "adv_raw_std", "adv_abs_max", "delta_std", "v_explained_var",
                         "v_pred_mean", "vtarget_mean", "grad_norm_pi", "grad_norm_v", "param_norm_pi", "kl_old_new",
                         "steps_per_sec"]}
    last_ret = float("nan")
    t_start = time.time()
    for it in range(iters):
        if deadline is not None and time.time() > deadline:
            break
        t0 = time.time()
        O, A, R, TM, END, NO, rets, lens = collect(env, pi, rng, batch_steps, state)
        V = vf.forward(O)[:, 0] * vscale
        Vn = vf.forward(NO)[:, 0] * vscale
        delta = td_residual(R, V, Vn, TM, gamma)
        adv = gae_recursion(delta, END, gamma, lam)
        vtarget = gae_recursion(delta, END, gamma, 1.0) + V  # lambda=1 return (paper fits V to discounted returns)
        ev = 1.0 - np.var(vtarget - V) / (np.var(vtarget) + 1e-12)
        a_use = (adv - adv.mean()) / (adv.std() + 1e-8) if adv_norm else adv
        logits_old = pi.forward(O)
        p_old = softmax(logits_old)
        lp, dl, ent = policy_loss(logits_old, A, a_use)
        g_pi = pi.backward(dl)
        opt_pi.step(g_pi)
        for _ in range(v_steps):  # value net: several Adam steps on the same batch, targets fixed
            lv, dv = value_loss(vf.forward(O), vtarget, vscale)
            g_v = vf.backward(dv)
            opt_v.step(g_v)
        p_new = softmax(pi.forward(O))
        kl = float((p_old * (np.log(p_old + 1e-12) - np.log(p_new + 1e-12))).sum(1).mean())
        if rets:
            last_ret = float(np.mean(rets))
        row = dict(iter=it, env_steps=(it + 1) * batch_steps, ep_return_mean=last_ret, ep_return_max=float(max(rets)) if rets else float("nan"),
                   ep_len_mean=float(np.mean(lens)) if lens else float("nan"), n_episodes=len(rets), pi_loss=lp, v_loss=lv,
                   entropy=ent, adv_raw_mean=float(adv.mean()), adv_raw_std=float(adv.std()), adv_abs_max=float(np.abs(adv).max()),
                   delta_std=float(delta.std()), v_explained_var=float(ev), v_pred_mean=float(V.mean()), vtarget_mean=float(vtarget.mean()),
                   grad_norm_pi=float(np.sqrt(sum((g ** 2).sum() for g in g_pi))), grad_norm_v=float(np.sqrt(sum((g ** 2).sum() for g in g_v))),
                   param_norm_pi=float(np.sqrt(sum((p ** 2).sum() for p in pi.params()))), kl_old_new=kl,
                   steps_per_sec=batch_steps / (time.time() - t0))
        for k, v in row.items():
            H[k].append(v)
        if log:
            log(row)
    env.close()
    H["wall_sec"] = time.time() - t_start
    H["config"] = dict(env=env_name, gamma=gamma, lam=lam, seed=seed, iters=iters, batch_steps=batch_steps, lr_pi=lr_pi, lr_v=lr_v,
                       v_steps=v_steps, hidden=hidden, adv_norm=adv_norm, vscale=vscale)
    return H, pi, vf
