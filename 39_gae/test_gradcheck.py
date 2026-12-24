"""float64 checks: (1) GAE recursion == direct sum == k-step mixture, (2) central-difference gradcheck of the policy + value loss
with an eps sweep. Writes logs/gradcheck.json and logs/gradcheck.log."""
import json, os
import numpy as np
from gae import *

os.makedirs("logs", exist_ok=True)
out = {"recursion": [], "gradcheck": []}
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

# ---- (1) recursion vs direct sum vs k-step mixture, random delta, random episode ends, every (gamma, lam) of the sweep
rng = np.random.default_rng(0)
worst = 0.0
for gamma in [0.96, 0.99, 0.995]:
    for lam in [0, 0.5, 0.9, 0.95, 0.99, 1]:
        delta = rng.standard_normal(300) * 3
        end = (rng.random(300) < 0.04).astype(float); end[-1] = 1
        a, b, c = gae_recursion(delta, end, gamma, lam), gae_direct(delta, end, gamma, lam), gae_kstep(delta, end, gamma, lam)
        e1, e2 = np.abs(a - b).max(), np.abs(a - c).max()
        out["recursion"].append(dict(gamma=gamma, lam=lam, recursion_vs_direct=e1, recursion_vs_kstep=e2))
        worst = max(worst, e1, e2)
P("GAE recursion vs direct sum vs k-step mixture, 18 (gamma,lam) pairs, 300 steps with random episode ends: worst abs diff %.2e" % worst)
# special cases: lam=0 -> delta, lam=1 -> discounted return - V (Eq. 17, 18)
T = 200; r = rng.standard_normal(T); v = rng.standard_normal(T); vn = np.r_[v[1:], 0.0]; term = np.zeros(T); term[-1] = 1; gamma = 0.99
d = td_residual(r, v, vn, term, gamma)
G = np.zeros(T); acc = 0
for t in range(T - 1, -1, -1):
    acc = r[t] + gamma * acc; G[t] = acc
e0 = np.abs(gae_recursion(d, term, gamma, 0.0) - d).max(); e1 = np.abs(gae_recursion(d, term, gamma, 1.0) - (G - v)).max()
P("lam=0 equals delta: %.2e ; lam=1 equals discounted return minus V: %.2e" % (e0, e1))
out["special_cases"] = dict(lam0_vs_delta=e0, lam1_vs_return_minus_v=e1)
assert worst < 1e-10 and e0 < 1e-12 and e1 < 1e-10

# ---- (2) gradcheck
rng = np.random.default_rng(1)
N, nobs, nact, vscale = 24, 4, 3, 50.0
pi, vf = MLP([nobs, 16, 16, nact], rng, out_gain=1.0), MLP([nobs, 16, 16, 1], rng)
obs = rng.standard_normal((N, nobs)); act = rng.integers(0, nact, N); adv = rng.standard_normal(N); vt = rng.standard_normal(N) * 30
L0, gpi, gvf = total_loss_and_grads(pi, vf, obs, act, adv, vt, vscale)
params = pi.params() + vf.params(); grads = gpi + gvf
names = [f"pi.{'Wb'[i % 2]}{i // 2}" for i in range(len(pi.params()))] + [f"vf.{'Wb'[i % 2]}{i // 2}" for i in range(len(vf.params()))]
loss = lambda: total_loss_and_grads(pi, vf, obs, act, adv, vt, vscale)[0]
P("loss %.6f; n tensors %d" % (L0, len(params)))
for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
    meds, maxs = [], []
    for p, g, nm in zip(params, grads, names):
        flat = p.reshape(-1); gf = g.reshape(-1); errs = []
        idx = rng.choice(flat.size, min(25, flat.size), replace=False)
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp_ = loss(); flat[i] = o - eps; lm_ = loss(); flat[i] = o
            num = (lp_ - lm_) / (2 * eps)
            errs.append(abs(gf[i] - num) / max(abs(gf[i]), abs(num), 1e-8))
        meds.append(float(np.median(errs))); maxs.append(float(np.max(errs)))
        out["gradcheck"].append(dict(eps=eps, tensor=nm, median_rel_err=meds[-1], max_rel_err=maxs[-1]))
    P("eps %.0e: worst tensor median rel err %.2e, worst single coordinate %.2e" % (eps, max(meds), max(maxs)))
    if eps in (1e-4, 1e-5, 1e-6):
        assert max(meds) < 1e-6, f"gradcheck failed at eps={eps}"
P("PASS")
json.dump(out, open("logs/gradcheck.json", "w"), indent=1)
open("logs/gradcheck.log", "w").write("\n".join(lines) + "\n")
