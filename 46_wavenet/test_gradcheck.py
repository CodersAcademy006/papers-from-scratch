"""float64 gradcheck for the WaveNet hand backward. Run: python test_gradcheck.py
Writes logs/gradcheck.json, logs/gradcheck.log (via tee in the notebook / manual), figures/gradcheck_summary.png.
1. every parameter tensor vs central differences (median relative error with an absolute floor), tol 1e-6.
2. eps sweep: error should be U-shaped (truncation on the right, round-off on the left); a real bug stays flat.
3. negative controls: wrong skip path, missing sigmoid derivative, wrong shift in the backward. Each MUST fail.
4. causality: perturbing x[t+k] never changes logits at t; empirical receptive field equals the formula.
5. fast (queue) generation logits == batch forward logits on a teacher-forced sequence, and fast samples == slow samples.
"""
import json, os
import numpy as np
import wavenet as wn

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
rng = np.random.default_rng(0)
dil = [1, 2, 4, 1, 2]
P = wn.init_params(rng, dil, C=4, S=6)
for k in P:  # nonzero biases and larger residual weights so every path matters
    if k.startswith(("b", "Wr", "Ws")): P[k] = P[k] + 0.3 * rng.standard_normal(P[k].shape)
B, T = 2, 24
seq = rng.integers(0, 256, (B, T + 1))
x, y = seq[:, :-1], seq[:, 1:]
mask = np.ones((B, T)); mask[:, :3] = 0
out, ok = {}, True


def check(name, val, tol, expect_fail=False):
    global ok
    good = (val > tol) if expect_fail else (val < tol)
    ok &= bool(good)
    out[name] = {"value": float(val), "tol": tol, "pass": bool(good), "expect_fail": expect_fail}
    print(f"{'PASS' if good else 'FAIL'}  {name:58s} {val:.3e} ({'>' if expect_fail else '<'} {tol:.0e})", flush=True)


def lossf(Pp): return wn.nll(wn.forward(Pp, x, dil)[0], y, mask)


def fd_entries(k, idx, eps):
    g = np.zeros(len(idx))
    for j, i in enumerate(idx):
        o = P[k].flat[i]
        P[k].flat[i] = o + eps; lp = lossf(P)
        P[k].flat[i] = o - eps; lm = lossf(P)
        P[k].flat[i] = o
        g[j] = (lp - lm) / (2 * eps)
    return g


def med_rel(a, b, floor=1e-9): return float(np.median(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)))


def pick(k, n=60):
    s = P[k].size
    return np.arange(s) if s <= n else rng.choice(s, n, replace=False)


def grad_err(G, eps=1e-4):
    """worst (over tensors) median relative error, plus per-tensor dict. Includes entries with zero true grad (floor handles it)."""
    per = {}
    for k in P:
        idx = pick(k)
        per[k] = med_rel(G[k].flat[idx], fd_entries(k, idx, eps))
    return max(per.values()), per


loss, G, _ = wn.loss_and_grads(P, x, y, dil, mask)
worst, per = grad_err(G)
out["per_tensor"] = per
print("n tensors", len(per), "worst tensor", max(per, key=per.get))
check("all tensors: worst median rel err vs central diff", worst, 1e-6)

# eps sweep on a few tensors, mean over tensors of the median rel error
sweep_keys = ["E1", "Wc0_1", "Wc1_3", "Ws_2", "Wr_0", "W1", "W2", "bc_4"]
eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11]
sweep, sweep_bug = [], []
_, Gbug, _ = wn.loss_and_grads(P, x, y, dil, mask, bug="no_sigmoid_deriv")
idxs = {k: pick(k, 30) for k in sweep_keys}
for e in eps_list:
    sweep.append(float(np.mean([med_rel(G[k].flat[idxs[k]], fd_entries(k, idxs[k], e)) for k in sweep_keys])))
    sweep_bug.append(float(np.mean([med_rel(Gbug[k].flat[idxs[k]], fd_entries(k, idxs[k], e)) for k in sweep_keys])))
    print(f"eps {e:.0e}  correct {sweep[-1]:.2e}  bug {sweep_bug[-1]:.2e}", flush=True)
out["eps_sweep"] = {"eps": eps_list, "correct": sweep, "bug_no_sigmoid_deriv": sweep_bug}
check("eps sweep: best correct error", min(sweep), 1e-7)
check("eps sweep: correct is U-shaped (ends worse than min)", min(sweep[0], sweep[-1]) / max(min(sweep), 1e-300), 10.0, expect_fail=True)
check("eps sweep: bug curve stays flat (min error)", min(sweep_bug), 1e-3, expect_fail=True)

# negative controls
for bug in ["no_skip_into_z", "no_sigmoid_deriv", "wrong_shift"]:
    _, Gb, _ = wn.loss_and_grads(P, x, y, dil, mask, bug=bug)
    ws = {}
    for k in P:
        idx = pick(k, 30); ws[k] = med_rel(Gb[k].flat[idx], fd_entries(k, idx, 1e-4))
    check(f"negative control {bug}: worst tensor error", max(ws.values()), 1e-3, expect_fail=True)

# causality + receptive field (float64, random weights)
lg = wn.forward(P, x, dil)[0]
x2 = x.copy(); x2[:, 15] = (x2[:, 15] + 7) % 256
lg2 = wn.forward(P, x2, dil)[0]
check("causality: logits at t<15 unchanged by a change at t=15", float(np.abs(lg[:, :15] - lg2[:, :15]).max()), 1e-12)
RFd = wn.receptive_field(dil)
Pr = wn.init_params(np.random.default_rng(1), dil, C=4, S=6)
for k in Pr:
    if k.startswith("Wr") or k.startswith("Ws"): Pr[k] = Pr[k] * 20  # make influence visible above float noise
Tl = RFd + 10
xb = np.random.default_rng(2).integers(0, 256, (1, Tl))
base = wn.forward(Pr, xb, dil)[0][0, -1]
changed = []
for k in range(Tl):
    xp = xb.copy(); xp[0, Tl - 1 - k] = (xp[0, Tl - 1 - k] + 100) % 256
    changed.append(float(np.abs(wn.forward(Pr, xp, dil)[0][0, -1] - base).max()) > 1e-13)
emp = max(i for i, c in enumerate(changed) if c) + 1
print("receptive field formula", RFd, "empirical", emp)
check("receptive field empirical == formula (abs diff)", abs(emp - RFd), 0.5)
out["receptive_field"] = {"formula": RFd, "empirical": emp}

# fast generation vs batch / slow
seq_f = rng.integers(0, 256, 40)
lg_b = wn.forward(P, seq_f[None, :], dil)[0][0]
g = wn.FastGen(P, dil)
lg_f = np.array([g.step(int(t)) for t in seq_f])
check("fast step logits vs batch forward (teacher forced, max abs)", float(np.abs(lg_f - lg_b).max()), 1e-11)
us = np.random.default_rng(3).random(60)
xf, lf = wn.generate_fast(P, dil, 60, us); xsl, ls = wn.generate_slow(P, dil, 60, us)
check("fast vs slow generation: max abs logit diff", float(np.abs(lf - ls).max()), 1e-11)
check("fast vs slow generation: #differing samples", float((xf != xsl).sum()), 0.5)

out["all_passed"] = bool(ok)
json.dump(out, open(os.path.join(HERE, "logs", "gradcheck.json"), "w"), indent=1)
print("ALL PASSED" if ok else "SOME FAILED")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].loglog(eps_list, sweep, "o-", label="correct backward"); ax[0].loglog(eps_list, sweep_bug, "s-", label="bug: no sigmoid derivative")
ax[0].set_xlabel("finite-difference eps"); ax[0].set_ylabel("mean median rel err"); ax[0].set_title("eps sweep"); ax[0].legend()
ks = list(per); ax[1].bar(range(len(ks)), [max(per[k], 1e-16) for k in ks]); ax[1].set_yscale("log"); ax[1].axhline(1e-6, c="r", ls="--")
ax[1].set_xlabel("parameter tensor index"); ax[1].set_ylabel("median rel err"); ax[1].set_title("per tensor (eps 1e-4)")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figures", "gradcheck_summary.png"), dpi=130)
raise SystemExit(0 if ok else 1)
