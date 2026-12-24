"""float64 gradcheck of the hand-written pointer-net / seq2seq backward on the paper's tasks (hull, sort, tsp), every parameter tensor,
all 3 output heads, plus an eps sweep and negative controls (injected bugs MUST be caught).
Run: python test_gradcheck.py   (writes logs/gradcheck.log, logs/gradcheck.json, figures/gradcheck_summary.png). Exit 1 on failure."""
import json, sys
from pathlib import Path
import numpy as np
import ptrnet, tasks

HERE = Path(__file__).resolve().parent
(HERE / "logs").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
LOG = open(HERE / "logs" / "gradcheck.log", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def setup(task, mode, n=6, B=3, seed=0):
    X, tgt, tm, _ = tasks.make_batch(task, n, B, np.random.default_rng(seed), np.float64)
    p = ptrnet.init(mode, V=n + 3, E=8, H=10, A=7, seed=seed, dtype=np.float64)
    for k in p:  # biases and the forget gate start at constants; randomise so every path has a non-trivial gradient
        p[k] = p[k] + 0.3 * np.random.default_rng(1).standard_normal(p[k].shape) * (p[k].ndim == 1)
    return p, X, tgt, tm

def check(p, mode, X, tgt, tm, eps, n_samples=12, seed=1):
    """per tensor: median over sampled entries of |num-ana| / max(|num|+|ana|, floor); best over eps (a relu-free net has no kinks, but 1e-8 grads need a floor)"""
    rng = np.random.default_rng(seed); _, G, _ = ptrnet.loss_grads(p, mode, X, tgt, tm); out = {}
    for k, W in p.items():
        flat = np.argwhere(np.ones(W.shape, bool)); pick = flat[rng.choice(len(flat), min(n_samples, len(flat)), replace=False)]; errs = []
        for ix in pick:
            ix = tuple(ix); o = W[ix]; best = np.inf
            for e in (eps if isinstance(eps, (list, tuple)) else [eps]):
                W[ix] = o + e; fp = ptrnet.loss_grads(p, mode, X, tgt, tm, False)[0]
                W[ix] = o - e; fm = ptrnet.loss_grads(p, mode, X, tgt, tm, False)[0]; W[ix] = o
                num = (fp - fm) / (2 * e); best = min(best, abs(num - G[k][ix]) / max(abs(num) + abs(G[k][ix]), 1e-6))
            errs.append(best)
        out[k] = (float(np.median(errs)), float(np.max(errs)))
    return out

ok, results = True, []
say("== gradcheck: float64, central difference, eps best-of (1e-4,1e-5,1e-6), 12 sampled entries per tensor, every tensor ==")
for task, mode in [("hull", "ptr"), ("sort", "ptr"), ("tsp", "ptr"), ("hull", "att"), ("tsp", "att"), ("hull", "plain"), ("sort", "plain")]:
    p, X, tgt, tm = setup(task, mode); res = check(p, mode, X, tgt, tm, [1e-4, 1e-5, 1e-6])
    worst = max(v[1] for v in res.values()); med = float(np.median([v[0] for v in res.values()])); good = worst < 1e-5; ok &= good
    results.append(dict(task=task, mode=mode, tensors=len(res), median=med, max=worst, ok=bool(good), per_tensor=res))
    say(f"{task:5s} {mode:5s} tensors={len(res):2d} median_rel_err={med:.1e} max_rel_err={worst:.1e} {'ok' if good else 'FAIL'}  worst tensor: {max(res, key=lambda k: res[k][1])}")

say("== eps sweep (hull, att head, median over all tensors): correct vs injected bugs ==")
eps_list = [10.0 ** -k for k in range(1, 11)]; sweep = {}
for name in ("correct", "no_softmax_jac", "no_forget_grad", "no_state_carry"):
    ptrnet.BUG = None if name == "correct" else name; row = []
    for eps in eps_list:
        p, X, tgt, tm = setup("hull", "att"); res = check(p, "att", X, tgt, tm, eps, n_samples=6); row.append(float(np.median([v[0] for v in res.values()])))
    sweep[name] = row; say(f"{name:15s}", " ".join(f"{v:.0e}" for v in row))
ptrnet.BUG = None
mins = {k: min(v) for k, v in sweep.items()}; say("min over eps:", {k: f"{v:.1e}" for k, v in mins.items()})
neg_ok = mins["correct"] < 1e-7 and all(mins[b] > 1e-4 for b in ("no_softmax_jac", "no_forget_grad", "no_state_carry"))
say("negative controls caught (every injected bug stays above 1e-4 at every eps, correct dips below 1e-7):", neg_ok); ok &= neg_ok
# extra negative control: pointer head with the forget-gate bug must also be caught (different code path than att)
ptrnet.BUG = "no_forget_grad"; p, X, tgt, tm = setup("tsp", "ptr"); r = check(p, "ptr", X, tgt, tm, [1e-4, 1e-5, 1e-6]); ptrnet.BUG = None
caught = max(v[1] for v in r.values()) > 1e-3; say("negative control, ptr head + no_forget_grad, max rel err", f"{max(v[1] for v in r.values()):.1e}", "caught" if caught else "MISSED"); ok &= caught
say("PASS" if ok else "FAIL")
json.dump(dict(ok=bool(ok), results=results, eps=eps_list, sweep=sweep), open(HERE / "logs" / "gradcheck.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in sweep.items(): ax[0].loglog(eps_list, v, "o-", label=k)
ax[0].axhline(1e-6, color="gray", ls=":"); ax[0].set_xlabel("finite-difference eps"); ax[0].set_ylabel("median relative error"); ax[0].invert_xaxis()
ax[0].set_title("eps sweep: noise gives a V, a bug gives a floor"); ax[0].legend(fontsize=8)
lab = [f"{r['task']} {r['mode']}" for r in results]; ax[1].barh(range(len(results)), [max(r["max"], 1e-16) for r in results]); ax[1].set_xscale("log")
ax[1].set_yticks(range(len(results))); ax[1].set_yticklabels(lab, fontsize=8); ax[1].axvline(1e-5, color="r", ls=":"); ax[1].set_title("max rel error over all tensors (best eps)")
plt.tight_layout(); plt.savefig(HERE / "figures" / "gradcheck_summary.png", dpi=120)
sys.exit(0 if ok else 1)
