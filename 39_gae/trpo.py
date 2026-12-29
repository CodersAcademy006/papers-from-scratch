"""TRPO + GAE on cart-pole, numpy only (paper Sec. 5-6): natural gradient by conjugate gradient with a hand-written
Fisher-vector product, KL line search, and the trust-region value fit. Advantages are not standardised."""
import numpy as np
from gae import MLP, softmax, td_residual, gae_recursion

MAX_LEN, N_TRAJ = 1000, 20


def cartpole_step(s, a):
    """Barto et al. cart-pole, same equations and constants as Gymnasium CartPole (Euler, tau 0.02). s: (n, 4)."""
    x, xd, th, thd = s.T
    f = np.where(a == 1, 10.0, -10.0)
    c, sn = np.cos(th), np.sin(th)
    tmp = (f + 0.05 * thd ** 2 * sn) / 1.1
    thacc = (9.8 * sn - c * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * c ** 2 / 1.1))
    xacc = tmp - 0.05 * thacc * c / 1.1
    s2 = np.stack([x + 0.02 * xd, xd + 0.02 * xacc, th + 0.02 * thd, thd + 0.02 * thacc], 1)
    return s2, (np.abs(s2[:, 0]) > 2.4) | (np.abs(s2[:, 2]) > 12 * 2 * np.pi / 360)


def rollout(pi, rng, n_traj=N_TRAJ, max_len=MAX_LEN):
    """n_traj whole episodes in lockstep. Returns obs, act, next_obs, terminal, end (each episode contiguous), lengths."""
    s = rng.uniform(-0.05, 0.05, (n_traj, 4))
    O = np.zeros((max_len, n_traj, 4)); NO = np.zeros_like(O)
    A = np.zeros((max_len, n_traj), int); TM = np.zeros((max_len, n_traj))
    length = np.zeros(n_traj, int)
    alive = np.arange(n_traj)
    for t in range(max_len):
        z = pi.forward(s)
        p1 = 0.5 * (1.0 + np.tanh(0.5 * (z[:, 1] - z[:, 0])))
        a = (rng.random(len(alive)) < p1).astype(int)
        s2, term = cartpole_step(s, a)
        O[t, alive], A[t, alive], NO[t, alive], TM[t, alive] = s, a, s2, term
        length[alive] = t + 1
        alive, s = alive[~term], s2[~term]
        if not len(alive):
            break
    take = lambda X: np.concatenate([X[:n, i] for i, n in enumerate(length)])
    END = np.zeros(length.sum()); END[np.cumsum(length) - 1] = 1.0
    return take(O), take(A), take(NO), take(TM), END, length


# ---------------------------------------------------------------- flat parameters and Jacobian products
def flat(arrs):
    return np.concatenate([a.ravel() for a in arrs])


def set_flat(net, v):
    i = 0
    for p in net.params():
        p[...] = v[i:i + p.size].reshape(p.shape); i += p.size


def jvp(net, x, v):
    """Forward mode: directional derivative of the net output along parameter vector v."""
    h, dh, i = x, np.zeros_like(x), 0
    for k, (W, b) in enumerate(zip(net.W, net.b)):
        dW = v[i:i + W.size].reshape(W.shape); i += W.size
        db = v[i:i + b.size]; i += b.size
        z, dz = h @ W + b, dh @ W + h @ dW + db
        if k < len(net.W) - 1:
            h = np.tanh(z); dh = (1.0 - h ** 2) * dz
    return dz


def fisher_vp(pi, obs, v, damping):
    """F v = mean J' (diag p - p p') J v + damping v."""
    p = softmax(pi.forward(obs))
    dz = jvp(pi, obs, v)
    u = p * (dz - (p * dz).sum(1, keepdims=True))
    return flat(pi.backward(u / len(obs))) + damping * v


def gauss_newton_vp(vf, obs, v, damping):
    """H v = mean J' J v + damping v, H being the Gauss-Newton Hessian of 0.5 mean (V - target)^2."""
    vf.forward(obs)
    return flat(vf.backward(jvp(vf, obs, v) / len(obs))) + damping * v


def cg(Av, b, iters=10, tol=1e-10):
    x = np.zeros_like(b); r = b.copy(); d = r.copy(); rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Ad = Av(d); alpha = rr / (d @ Ad)
        x += alpha * d; r -= alpha * Ad
        new = r @ r; d = r + (new / rr) * d; rr = new
    return x


def surrogate(pi, obs, act, adv, logp_old):
    """mean(pi(a|s)/pi_old(a|s) * adv), to be maximised."""
    p = softmax(pi.forward(obs))
    return float(np.mean(np.exp(np.log(p[np.arange(len(act)), act] + 1e-300) - logp_old) * adv))


def surrogate_grad(pi, obs, act, adv):
    """Gradient of the surrogate at theta = theta_old."""
    p = softmax(pi.forward(obs))
    onehot = np.eye(p.shape[1])[act]
    return flat(pi.backward(adv[:, None] * (onehot - p) / len(act)))


def mean_kl(p_old, p_new):
    return float((p_old * (np.log(p_old + 1e-300) - np.log(p_new + 1e-300))).sum(1).mean())


def trpo_step(pi, obs, act, adv, delta=0.01, damping=1e-4, cg_iters=10):
    theta = flat(pi.params())
    p_old = softmax(pi.forward(obs))
    logp_old = np.log(p_old[np.arange(len(act)), act] + 1e-300)
    L0 = surrogate(pi, obs, act, adv, logp_old)
    g = surrogate_grad(pi, obs, act, adv)
    Av = lambda v: fisher_vp(pi, obs, v, damping)
    x = cg(Av, g, cg_iters)
    xAx = x @ Av(x)
    if not xAx > 0:
        return 0.0, 0.0
    full = np.sqrt(2 * delta / xAx) * x
    for k in range(10):
        set_flat(pi, theta + 0.5 ** k * full)
        kl = mean_kl(p_old, softmax(pi.forward(obs)))
        gain = surrogate(pi, obs, act, adv, logp_old) - L0
        if kl <= delta and gain > 0:
            return kl, gain
    set_flat(pi, theta)
    return 0.0, 0.0


def value_step(vf, obs, target, eps=0.01, damping=1e-4, cg_iters=10):
    """min mean (V - target)^2 s.t. mean (V - V_old)^2 / (2 sigma^2) <= eps, sigma^2 = current MSE (paper Eq. 28-30).
    The step is never longer than the Gauss-Newton step itself."""
    theta = flat(vf.params())
    diff = vf.forward(obs)[:, 0] - target
    sigma2 = float(np.mean(diff ** 2))
    g = flat(vf.backward(diff[:, None] / len(obs)))
    Av = lambda v: gauss_newton_vp(vf, obs, v, damping)
    x = cg(Av, g, cg_iters)
    xAx = x @ Av(x)
    if xAx > 0:
        set_flat(vf, theta - min(1.0, np.sqrt(2 * eps * sigma2 / xAx)) * x)


def train(gamma, lam, seed, iters, n_traj=N_TRAJ, max_len=MAX_LEN, delta=0.01, v_eps=0.01):
    rng = np.random.default_rng(seed)
    pi = MLP([4, 2], rng, out_gain=0.0)          # linear policy
    vf = MLP([4, 20, 1], rng, out_gain=0.1)      # one 20-unit hidden layer
    H = {k: [] for k in ["ep_len_mean", "kl", "surr_gain", "v_explained_var", "adv_std", "steps"]}
    for _ in range(iters):
        O, A, NO, TM, END, length = rollout(pi, rng, n_traj, max_len)
        V, Vn = vf.forward(O)[:, 0], vf.forward(NO)[:, 0]
        adv = gae_recursion(td_residual(1.0, V, Vn, TM, gamma), END, gamma, lam)
        target = gae_recursion(td_residual(1.0, V, Vn, TM, gamma), END, gamma, 1.0) + V
        kl, gain = trpo_step(pi, O, A, adv, delta)
        value_step(vf, O, target, v_eps)         # after the policy step, so V never saw this batch when used
        H["ep_len_mean"].append(float(length.mean())); H["kl"].append(kl); H["surr_gain"].append(gain)
        H["v_explained_var"].append(float(1 - np.var(target - V) / (np.var(target) + 1e-12)))
        H["adv_std"].append(float(adv.std())); H["steps"].append(int(length.sum()))
    return H, pi, vf
