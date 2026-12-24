"""Actor-critic in numpy with hand-written backward and the PPO loss (Schulman et al. 2017, Eq. 7, 8, 9).
Policy and value are separate tanh MLPs (so c1 only scales the value term). Discrete: softmax logits. Continuous:
diagonal Gaussian, state-independent log-std parameter. dtype is a constructor argument (float64 for gradcheck)."""
import numpy as np


def ortho(rng, nin, nout, gain, dt):
    a = rng.standard_normal((max(nin, nout), min(nin, nout)))
    q, r = np.linalg.qr(a); q = q * np.sign(np.diag(r))
    w = q if nin >= nout else q.T
    return (gain * w[:nin, :nout]).astype(dt)


class MLP:
    """tanh hidden layers, linear output. params: list of [W, b] per layer."""

    def __init__(s, nin, nout, hidden, out_gain, rng, dt):
        sizes = [nin, *hidden, nout]
        s.W = [ortho(rng, a, b, np.sqrt(2) if i < len(sizes) - 2 else out_gain, dt) for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))]
        s.b = [np.zeros(b, dt) for b in sizes[1:]]
        s.dW, s.db = [np.zeros_like(w) for w in s.W], [np.zeros_like(b) for b in s.b]

    def forward(s, x):
        s.h = [x]
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            x = x @ W + b
            if i < len(s.W) - 1: x = np.tanh(x)
            s.h.append(x)
        return x

    def backward(s, d):
        for i in reversed(range(len(s.W))):
            if i < len(s.W) - 1: d = d * (1 - s.h[i + 1] ** 2)
            s.dW[i], s.db[i] = s.h[i].T @ d, d.sum(0)
            d = d @ s.W[i].T

    def plist(s, tag):
        return [(f"{tag}.W{i}", s.W[i], s.dW[i]) for i in range(len(s.W))] + [(f"{tag}.b{i}", s.b[i], s.db[i]) for i in range(len(s.W))]


class ActorCritic:
    def __init__(s, nobs, nact, discrete, hidden=(64, 64), seed=0, dt=np.float32, log_std0=0.0):
        r = np.random.default_rng(seed); s.discrete, s.nact, s.dt = discrete, nact, dt
        s.pi = MLP(nobs, nact, hidden, 0.01, r, dt); s.v = MLP(nobs, 1, hidden, 1.0, r, dt)
        s.logstd = np.full(nact, log_std0, dt); s.dlogstd = np.zeros(nact, dt)

    def params(s):
        out = s.pi.plist("pi") + s.v.plist("v")
        if not s.discrete: out.append(("logstd", s.logstd, s.dlogstd))
        return out

    def dist(s, obs):
        """returns the policy parameters: logits (N,K) or mean (N,A)."""
        return s.pi.forward(obs.astype(s.dt))

    def value(s, obs):
        return s.v.forward(obs.astype(s.dt))[:, 0]

    def logp(s, out, act):
        if s.discrete:
            z = out - out.max(1, keepdims=True); lse = np.log(np.exp(z).sum(1))
            return z[np.arange(len(act)), act] - lse
        std = np.exp(s.logstd)
        return (-0.5 * ((act - out) / std) ** 2 - s.logstd - 0.5 * np.log(2 * np.pi)).sum(1)

    def sample(s, out, rng):
        if s.discrete:
            p = np.exp(out - out.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            return (p.cumsum(1) > rng.random((len(p), 1))).argmax(1)
        return out + np.exp(s.logstd) * rng.standard_normal(out.shape)

    def old_params(s, out):
        """snapshot of pi_old needed for the KL term: (logits or mean, logstd)."""
        return out.copy(), s.logstd.copy()


def ppo_loss(ac, obs, act, adv, old_logp, old, ret, mode="clip", eps=0.2, beta=1.0, c1=0.5, c2=0.0, bug=None):
    """Loss to MINIMISE:  -E[surrogate] + c1 * E[(V - ret)^2] - c2 * E[entropy]  (+ beta * E[KL(old||new)] in kl mode).
    mode: clip (Eq. 7) | noclip (r*A) | kl (r*A - beta*KL, Eq. 8). Writes grads into ac.params(). Returns a dict of diagnostics.
    bug: injected defect for the gradcheck eps sweep ('clipmask' ignores the clip mask, 'entropy' drops dH/dtheta)."""
    N = len(adv); dt = ac.dt
    out = ac.dist(obs); lp = ac.logp(out, act); r = np.exp(lp - old_logp)
    unc, cl = r * adv, np.clip(r, 1 - eps, 1 + eps) * adv
    if mode == "clip":
        surr = np.minimum(unc, cl); active = unc <= cl
        if bug == "clipmask": active = np.ones_like(active)
    else:
        surr, active = unc, np.ones(N, bool)
    dlp = -(active * unc) / N  # d(-mean surr)/d logp_i, since d r/d logp = r
    ologit, olstd = old
    if ac.discrete:
        z = out - out.max(1, keepdims=True); e = np.exp(z); p = e / e.sum(1, keepdims=True); lg = np.log(p + 1e-300)
        oz = ologit - ologit.max(1, keepdims=True); po = np.exp(oz); po /= po.sum(1, keepdims=True)
        ent = -(p * lg).sum(1); kl = (po * (np.log(po + 1e-300) - lg)).sum(1)
        onehot = np.zeros_like(p); onehot[np.arange(N), act] = 1
        dz = dlp[:, None] * (onehot - p)
        if c2: dz += c2 * (p * (lg + ent[:, None])) / N * (0 if bug == "entropy" else 1)
        if mode == "kl": dz += beta * (p - po) / N
        ac.pi.forward(obs.astype(dt)); ac.pi.backward(dz.astype(dt))
    else:
        std = np.exp(ac.logstd); mu = out; lstd = ac.logstd
        dmu = dlp[:, None] * (act - mu) / std ** 2
        dls = (dlp[:, None] * (((act - mu) / std) ** 2 - 1)).sum(0)
        ent = np.full(N, (lstd + 0.5 * np.log(2 * np.pi * np.e)).sum())
        ostd = np.exp(olstd)
        kl = (lstd - olstd + (ostd ** 2 + (ologit - mu) ** 2) / (2 * std ** 2) - 0.5).sum(1)
        if c2 and bug != "entropy": dls += -c2 * np.ones_like(lstd)  # d(-c2 mean H)/d logstd, H sums over action dims
        if mode == "kl":
            dmu += beta * (mu - ologit) / std ** 2 / N
            dls += beta * (1 - (ostd ** 2 + (ologit - mu) ** 2) / std ** 2).sum(0) / N
        ac.pi.forward(obs.astype(dt)); ac.pi.backward(dmu.astype(dt)); ac.dlogstd[:] = dls
    v = ac.value(obs); dv = (2 * c1 / N) * (v - ret)
    ac.v.backward(dv[:, None].astype(dt))
    L = -surr.mean() + c1 * ((v - ret) ** 2).mean() - c2 * ent.mean() + (beta * kl.mean() if mode == "kl" else 0.0)
    return dict(loss=float(L), r=r, kl=float(kl.mean()), ent=float(ent.mean()), vloss=float(((v - ret) ** 2).mean()),
                clipfrac=float((np.abs(r - 1) > eps).mean()), pg=float(-surr.mean()))


class Adam:
    def __init__(s, ac, lr, b1=0.9, b2=0.999, eps=1e-8, max_gn=0.5):
        s.ac, s.lr, s.b1, s.b2, s.eps, s.max_gn, s.t = ac, lr, b1, b2, eps, max_gn, 0
        s.m = {n: np.zeros_like(p) for n, p, _ in ac.params()}; s.v = {n: np.zeros_like(p) for n, p, _ in ac.params()}

    def step(s):
        ps = s.ac.params(); gn = float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for _, _, g in ps)))
        sc = min(1.0, s.max_gn / (gn + 1e-12)) if s.max_gn else 1.0; s.t += 1
        for n, p, g in ps:
            g = g * sc; s.m[n] = s.b1 * s.m[n] + (1 - s.b1) * g; s.v[n] = s.b2 * s.v[n] + (1 - s.b2) * g * g
            p -= (s.lr * (s.m[n] / (1 - s.b1 ** s.t)) / (np.sqrt(s.v[n] / (1 - s.b2 ** s.t)) + s.eps)).astype(p.dtype)
        return gn
