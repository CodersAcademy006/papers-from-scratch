"""Finite-difference check of the manual backward. float64, tiny dims, padded text and padded frames, fixed prenet dropout masks.
Median relative error per tensor (abs floor in the denominator), 40 random entries each. Then an eps sweep (a correct gradient gives a V/U shape:
truncation error falls with eps, float64 round-off rises; a real bug stays flat) and two NEGATIVE CONTROLS that inject a known backward bug and must be caught.
usage: python test_gradcheck.py   (writes logs/gradcheck.log, logs/gradcheck.json, figures/gradcheck_summary.png)"""
import numpy as np, sys, json, os
import tacotron2 as T
from tacotron2 import init_r, loss_grads
os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
LOG = open("logs/gradcheck.log", "w")
def out(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
rng = np.random.default_rng(1); B, Tc, Td, r, M, K, KL = 4, 6, 3, 2, 5, 3, 3
p = init_r(r, M=M, E=6, C=6, K=K, He=4, Hd=7, A=5, F=3, KL=KL, P=5, Cp=6, nPost=3, seed=3, dtype=np.float64)
for k in p: p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.3  # perturb so gate/attention/stop grads sit above round-off
txt = rng.integers(1, T.VOCAB, (B, Tc)); cl = np.array([6, 4, 5, 3]); cm = (np.arange(Tc)[None] < cl[:, None]).astype(float); txt = txt * cm.astype(int)
mel = rng.standard_normal((B, Td * r, M)); fl = np.array([6, 5, 4, 2]); fm = (np.arange(Td * r)[None] < fl[:, None]).astype(float); mel = mel * fm[..., None]
stop_t = (np.arange(Td)[None] >= (np.ceil(fl / r) - 1)[:, None]).astype(float)
dm1 = (rng.random((Td, B, 5)) > 0.5) * 2.0; dm2 = (rng.random((Td, B, 5)) > 0.5) * 2.0
f = lambda: loss_grads(p, txt, cm, mel, fm, stop_t, r, dm1, dm2, True, K, KL)
fl_ = lambda: loss_grads(p, txt, cm, mel, fm, stop_t, r, dm1, dm2, False, K, KL)[0]


def check(eps, keys=None, n=40, verbose=True):
    L, G, _ = f(); res = {}
    for k in keys or p:
        flat = p[k].reshape(-1); idx = np.random.default_rng(7).choice(flat.size, min(n, flat.size), replace=False); errs = []
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = fl_(); flat[i] = o - eps; lm = fl_(); flat[i] = o
            g = G[k].reshape(-1)[i]; nu = (lp - lm) / (2 * eps); errs.append(abs(g - nu) / max(1e-8, abs(g) + abs(nu)))
        res[k] = (float(np.median(errs)), float(max(errs)))
        if verbose: out(f"{k:5s} median {res[k][0]:.2e} max {res[k][1]:.2e}", "OK" if res[k][0] < 1e-5 else "FAIL")
    return L, res


L, res = check(1e-6); bad = sum(v[0] > 1e-5 for v in res.values()); out("loss", L, "tensors", len(res), "FAILED" if bad else "ALL OK")
# eps sweep on tensors that exercise every path: attention (Wq, Kf), decoder LSTM (dw), prenet (p1w), encoder LSTM (lfw), conv (c1w), postnet (n0w), stop head (Ws)
SW = ["Wq", "Kf", "dw", "p1w", "lfw", "c1w", "n0w", "Ws"]; EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]; sweep = {k: [] for k in SW}
for e in EPS:
    _, rr = check(e, SW, 20, False)
    for k in SW: sweep[k].append(rr[k][0])
out("eps sweep (median rel err)"); out("eps      " + " ".join(f"{k:>9s}" for k in SW))
for i, e in enumerate(EPS): out(f"{e:.0e}  " + " ".join(f"{sweep[k][i]:9.1e}" for k in SW))
# V shape: best eps in the interior, both ends worse
vshape = all(0 < int(np.argmin(sweep[k])) < len(EPS) - 1 and sweep[k][0] > 3 * min(sweep[k]) and sweep[k][-1] > 3 * min(sweep[k]) for k in SW)
out("V/U shape for every swept tensor:", vshape)
# negative controls: inject a known backward bug, the check MUST fail on the tensors it touches
neg = {}
for name, bug, keys in (("no_cum_grad", "no_cum_grad", ["Kf", "Wq", "dw", "va"]), ("no_mask_bwd", "no_mask_bwd", ["p1w", "p1b", "p2w"])):
    T.BUGS.add(bug); _, rr = check(1e-6, keys, 40, False); T.BUGS.discard(bug); worst = max(v[0] for v in rr.values()); caught = worst > 1e-3
    out(f"negative control {name}: worst median rel err {worst:.2e}", "CAUGHT" if caught else "MISSED (bad)", {k: f"{v[0]:.1e}" for k, v in rr.items()}); neg[name] = (worst, caught)
ok = (not bad) and vshape and all(c for _, c in neg.values())
json.dump(dict(per_tensor=res, eps=EPS, sweep=sweep, vshape=bool(vshape), negative={k: [v[0], bool(v[1])] for k, v in neg.items()}, passed=bool(ok)), open("logs/gradcheck.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2)); ks = list(res); ax[0].barh(range(len(ks)), [max(res[k][0], 1e-14) for k in ks]); ax[0].set_yticks(range(len(ks))); ax[0].set_yticklabels(ks, fontsize=6)
ax[0].set_xscale("log"); ax[0].axvline(1e-5, c="r", ls="--"); ax[0].set_title("median rel err per tensor (eps 1e-6), red = 1e-5 bar")
for k in SW: ax[1].loglog(EPS, np.maximum(sweep[k], 1e-14), "o-", label=k)
ax[1].set_xlabel("eps"); ax[1].set_title("eps sweep: V/U shape = real gradient"); ax[1].legend(fontsize=7)
ax[2].bar(["correct"] + list(neg), [max(v[0] for v in res.values())] + [v[0] for v in neg.values()], color=["g", "r", "r"]); ax[2].set_yscale("log"); ax[2].axhline(1e-5, c="k", ls="--")
ax[2].set_title("worst median rel err: correct vs injected bugs"); plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=110)
out("GRADCHECK", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)
