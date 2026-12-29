"""Checks for trpo.py. Writes logs/trpo_check.log."""
import os
import numpy as np
import gymnasium as gym
from trpo import *

lines = []
def P(s):
    print(s, flush=True); lines.append(s)
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
rng = np.random.default_rng(0)

env = gym.make("CartPole-v1").unwrapped
env.reset(seed=0)
worst, mism = 0.0, 0
for _ in range(2000):
    s = rng.uniform(-1, 1, 4) * [2.3, 2, 0.2, 2]; a = int(rng.integers(2))
    env.state = s.copy(); env.steps_beyond_terminated = None
    ob, _, term, _, _ = env.step(a)
    s2, t2 = cartpole_step(s[None], np.array([a]))
    worst = max(worst, np.abs(s2[0] - ob).max()); mism += bool(t2[0]) != term
P(f"cartpole_step vs gymnasium, 2000 random (s,a): max state diff {worst:.1e}, termination mismatches {mism}")
assert worst < 1e-6 and mism == 0

for sizes in ([4, 2], [4, 8, 2]):
    pi = MLP(sizes, rng, out_gain=1.0)
    obs = rng.standard_normal((64, 4)); act = rng.integers(0, 2, 64); adv = rng.standard_normal(64)
    theta = flat(pi.params()).copy(); n = len(theta)
    p_old = softmax(pi.forward(obs)).copy(); logp = np.log(p_old[np.arange(64), act])

    def at(th, fn):
        set_flat(pi, th); out = fn(); set_flat(pi, theta); return out
    kl = lambda th: at(th, lambda: mean_kl(p_old, softmax(pi.forward(obs))))
    kl_grad = lambda th: at(th, lambda: flat(pi.backward((softmax(pi.forward(obs)) - p_old) / 64)))
    L = lambda th: at(th, lambda: surrogate(pi, obs, act, adv, logp))
    I = np.eye(n)
    g_fd = np.array([(L(theta + 1e-6 * e) - L(theta - 1e-6 * e)) / 2e-6 for e in I])
    P(f"sizes {sizes} ({n} params): surrogate gradient vs finite diff, rel err {rel(surrogate_grad(pi, obs, act, adv), g_fd):.1e}")
    off = theta + 0.3 * rng.standard_normal(n)
    kg_fd = np.array([(kl(off + 1e-6 * e) - kl(off - 1e-6 * e)) / 2e-6 for e in I])
    P(f"  KL gradient vs finite diff of KL, rel err {rel(kl_grad(off), kg_fd):.1e}")
    errs, bad = [], []
    for _ in range(10):
        v = rng.standard_normal(n); v /= np.linalg.norm(v)
        hv_fd = (kl_grad(theta + 1e-5 * v) - kl_grad(theta - 1e-5 * v)) / 2e-5
        errs.append(rel(fisher_vp(pi, obs, v, 0.0), hv_fd))
        p = softmax(pi.forward(obs)); dz = jvp(pi, obs, v)   # injected bug: drop the p p' term
        bad.append(rel(flat(pi.backward(p * dz / 64)), hv_fd))
    P(f"  Fisher-vector product vs finite-diff Hessian-vector product of KL, 10 directions: worst rel err {max(errs):.1e}")
    P(f"  same check on a broken FVP (p p' term dropped): smallest rel err {min(bad):.1e}")
    assert max(errs) < 1e-6 and min(bad) > 1e-2
    F = np.array([fisher_vp(pi, obs, e, 1e-2) for e in I])
    b = surrogate_grad(pi, obs, act, adv)
    x = cg(lambda v: fisher_vp(pi, obs, v, 1e-2), b, iters=10 * n, tol=1e-28)
    e = rel(x, np.linalg.solve(F, b))
    P(f"  CG vs dense solve (damping 1e-2): rel err {e:.1e}; max |F - F'| {np.abs(F - F.T).max():.1e}")
    assert e < 1e-6

vf = MLP([4, 20, 1], rng, out_gain=1.0)
obs = rng.standard_normal((64, 4)); theta = flat(vf.params()).copy()
V0 = vf.forward(obs).copy()
def vgrad(th):
    set_flat(vf, th); g = flat(vf.backward((vf.forward(obs) - V0) / 64)); set_flat(vf, theta); return g
errs = []
for _ in range(10):
    v = rng.standard_normal(len(theta)); v /= np.linalg.norm(v)
    errs.append(rel(gauss_newton_vp(vf, obs, v, 0.0), (vgrad(theta + 1e-5 * v) - vgrad(theta - 1e-5 * v)) / 2e-5))
P(f"value Gauss-Newton vector product vs finite diff (zero residual), worst rel err {max(errs):.1e}")
assert max(errs) < 1e-6
P("PASS")
os.makedirs("logs", exist_ok=True)
open("logs/trpo_check.log", "w").write("\n".join(lines) + "\n")
