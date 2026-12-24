"""float64 central-difference gradcheck of the full BPTT (controller, both heads, memory, output) for the three model kinds,
eps sweep (U shape = correct gradient, flat = bug), and 3 negative controls that inject a known backward bug and MUST be caught.
Writes logs/gradcheck.json, logs/gradcheck.log, figures/gradcheck_summary.png."""
import json, os
import numpy as np
import ntm
from ntm import NTM

os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

CFGS = {"ntm_lstm": dict(ctrl="lstm", mem=True), "ntm_ff": dict(ctrl="ff", mem=True), "lstm": dict(ctrl="lstm", mem=False)}
EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
FLOOR = 1e-7   # absolute floor in the relative error (tiny gradients are dominated by round-off)


def build(name, seed=0):
    rng = np.random.default_rng(seed)
    dx, dy, T, B = 5, 4, 6, 3
    net = NTM(dx, dy, H=6, N=8, M=5, seed=seed, **CFGS[name])
    for k in net.p:   # nonzero biases and larger weights so every path (gates, shifts, sharpening, erase) carries real signal
        net.p[k] = net.p[k] + 0.3 * rng.standard_normal(net.p[k].shape)
    if net.mem: net.M0 = 0.3 * rng.standard_normal(net.M0.shape)
    X = rng.standard_normal((T, B, dx)); Y = (rng.random((T, B, dy)) < 0.5).astype(float)
    mask = (rng.random((T, B)) < 0.6).astype(float); mask[-1] = 1
    return net, X, Y, mask


def check(net, X, Y, mask, eps, rng, ncoord=20):
    L, G, _ = net.loss_grads(X, Y, mask)
    res = {}
    for k, p in net.p.items():
        flat, gf = p.reshape(-1), G[k].reshape(-1); errs = []
        for i in rng.choice(flat.size, min(ncoord, flat.size), replace=False):
            o = flat[i]; flat[i] = o + eps; lp = net.loss_grads(X, Y, mask)[0]; flat[i] = o - eps; lm = net.loss_grads(X, Y, mask)[0]; flat[i] = o
            num = (lp - lm) / (2 * eps)
            errs.append(abs(gf[i] - num) / max(abs(gf[i]), abs(num), FLOOR))
        res[k] = float(np.median(errs))
    return L, res


out = {"eps_sweep": {}, "negative": {}}
for name in CFGS:
    net, X, Y, mask = build(name)
    L, _ = check(net, X, Y, mask, 1e-5, np.random.default_rng(0), 1)
    P(f"== {name}: params {net.n_params()}, loss {L:.5f}, tensors {list(net.p)}")
    out["eps_sweep"][name] = {}
    for eps in EPS:
        _, res = check(net, X, Y, mask, eps, np.random.default_rng(1))
        w = max(res.values()); out["eps_sweep"][name][eps] = res
        P(f"  eps {eps:.0e}: worst tensor median rel err {w:.2e}  (" + ", ".join(f"{k} {v:.1e}" for k, v in res.items()) + ")")
        if eps in (1e-4, 1e-5, 1e-6): assert w < 1e-6, f"{name}: gradcheck failed at eps={eps}"
    sw = [max(out["eps_sweep"][name][e].values()) for e in EPS]
    assert sw[0] > 3 * min(sw) and sw[-1] > 3 * min(sw), f"{name}: no U shape in the eps sweep (flat would mean a bug): {sw}"
P("positive checks PASS (median rel err < 1e-6 at eps 1e-4, 1e-5, 1e-6 for every tensor, U shaped eps sweep)")

# negative controls: break one backward piece, the same check must now fail
for bug, name in (("no_dgam", "ntm_lstm"), ("no_shift", "ntm_ff"), ("no_memcarry", "ntm_lstm")):
    net, X, Y, mask = build(name); ntm.BUG.add(bug)
    _, res = check(net, X, Y, mask, 1e-5, np.random.default_rng(1)); ntm.BUG.discard(bug)
    w = max(res.values()); out["negative"][bug] = dict(model=name, worst=w, per_tensor=res)
    P(f"negative control {bug} on {name}: worst median rel err {w:.2e} -> " + ("CAUGHT" if w > 1e-3 else "MISSED"))
    assert w > 1e-3, f"negative control {bug} was not caught"
P("PASS")
json.dump(out, open("logs/gradcheck.json", "w"), indent=1)
open("logs/gradcheck.log", "w").write("\n".join(lines) + "\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name in CFGS: ax[0].loglog(EPS, [max(out["eps_sweep"][name][e].values()) for e in EPS], "o-", label=name)
ax[0].axhline(1e-6, color="gray", ls=":"); ax[0].set_xlabel("eps"); ax[0].set_ylabel("worst tensor median rel err"); ax[0].set_title("eps sweep (U shape = correct)"); ax[0].legend()
ok = max(max(out["eps_sweep"][n][1e-5].values()) for n in CFGS)
ax[1].bar(["correct (worst of 3)"] + list(out["negative"]), [ok] + [v["worst"] for v in out["negative"].values()], color=["tab:green", "tab:red", "tab:red", "tab:red"])
ax[1].set_yscale("log"); ax[1].axhline(1e-3, color="gray", ls=":"); ax[1].set_title("negative controls at eps 1e-5"); ax[1].tick_params(axis="x", labelrotation=15)
plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=120)
