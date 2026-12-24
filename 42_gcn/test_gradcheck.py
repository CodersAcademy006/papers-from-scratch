"""float64 gradcheck of the hand-written GCN backward on real Cora, plus an eps sweep that tells float noise from a real bug.
Run: python test_gradcheck.py   (writes logs/gradcheck.log, logs/gradcheck.json, figures/gradcheck_*.png). Exit 1 on failure."""
import json, sys, time
from pathlib import Path
import numpy as np
import gcn

HERE = Path(__file__).resolve().parent
(HERE / "logs").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
LOG = open(HERE / "logs" / "gradcheck.log", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

X, A, y, split = gcn.load_cora()
tr = split["train"]


def make(depth, kind, dropout, seed=0):
    return gcn.GCN([X.shape[1]] + [16] * (depth - 1) + [7], gcn.propagation_matrix(A, kind), np.random.default_rng(seed), dropout, 5e-4)


def total(net, mask_seed):
    net.rng = np.random.default_rng(mask_seed)  # same dropout masks on every call
    out = net.forward(X, train=net.p > 0)
    ce, reg = net.loss(out, y, tr)
    return ce + reg


class Buggy(gcn.GCN):
    """backward with one deliberate bug, to show what a real bug looks like in the eps sweep."""
    bug = None
    def backward(self, logits, y_, idx):
        g = super().backward(logits, y_, idx)
        if self.bug == "no_l2_grad":
            g[0] = g[0] - self.l2 * self.W[0]
        elif self.bug == "scale_1pct":
            g[0] = g[0] * 1.01
        elif self.bug == "no_relu_mask":  # recompute layer-0 grad without the relu derivative (depth 2)
            Hd, m, Z = self.cache[0]
            z = logits[idx] - logits[idx].max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
            pr[np.arange(len(idx)), y_[idx]] -= 1.0
            dZ = np.zeros_like(logits); dZ[idx] = pr / len(idx)
            dH = (self.A.T @ dZ) @ self.W[1].T
            if self.cache[1][1] is not None: dH = dH * self.cache[1][1]
            g[0] = Hd.T @ (self.A.T @ dH) + self.l2 * self.W[0]
        return g


def check(net, n_samples, eps, mask_seed=123, rng=None, layers=None):
    rng = rng or np.random.default_rng(1)
    net.rng = np.random.default_rng(mask_seed)
    out = net.forward(X, train=net.p > 0)
    grads = net.backward(out, y, tr)
    errs = []
    for l, W in enumerate(net.W):
        if layers is not None and l not in layers:
            continue
        # sample entries with a nonzero gradient where possible, plus a few arbitrary ones
        nz = np.argwhere(np.abs(grads[l]) > 1e-9)
        pick = nz[rng.choice(len(nz), min(n_samples, len(nz)), replace=False)] if len(nz) else np.zeros((0, 2), int)
        for i, j in pick:
            o, ana, best = W[i, j], grads[l][i, j], np.inf
            for e_ in (eps if isinstance(eps, (list, tuple)) else [eps]):
                # a relu kink inside [w-eps, w+eps] spoils one eps, not all of them; a real bug is bad at every eps (see the sweep)
                W[i, j] = o + e_; fp = total(net, mask_seed)
                W[i, j] = o - e_; fm = total(net, mask_seed)
                W[i, j] = o
                num = (fp - fm) / (2 * e_)
                best = min(best, abs(num - ana) / max(abs(num) + abs(ana), 1e-6))  # abs floor so ~1e-7 grads do not trip on float noise
                if best < 1e-6:
                    break
            errs.append(best)
    return np.array(errs)


EPS = [1e-4, 1e-5, 1e-6]
results, ok = [], True
say("== gradcheck, real Cora, float64, central difference eps in (1e-4, 1e-5, 1e-6) best-of, 25 sampled entries per weight matrix ==")
for depth in (1, 2, 3, 4):
    for kind in ("renorm", "ipa", "sym", "raw", "mlp"):
        if depth > 2 and kind not in ("renorm", "mlp"):
            continue
        e = check(make(depth, kind, 0.0), 25, EPS)
        r = dict(depth=depth, kind=kind, dropout=0.0, median=float(np.median(e)), max=float(e.max()), n=len(e), ok=bool(e.max() < 1e-5))
        results.append(r); ok &= r["ok"]; say(r)
for depth in (2, 3):
    e = check(make(depth, "renorm", 0.5), 25, EPS)
    r = dict(depth=depth, kind="renorm", dropout=0.5, median=float(np.median(e)), max=float(e.max()), n=len(e), ok=bool(e.max() < 1e-5))
    results.append(r); ok &= r["ok"]; say(r, "(fixed dropout masks)")

say("== eps sweep, depth 2 renorm, first-layer entries only: correct backward vs injected bugs ==")
eps_list = [10.0 ** -k for k in range(1, 13)]
sweep = {}
for name in ("correct", "no_l2_grad", "scale_1pct", "no_relu_mask"):
    row = []
    for eps in eps_list:
        net = Buggy([X.shape[1], 16, 7], gcn.propagation_matrix(A, "renorm"), np.random.default_rng(0), 0.0, 5e-4)
        net.bug = None if name == "correct" else name
        row.append(float(np.median(check(net, 15, eps, rng=np.random.default_rng(2), layers=[0]))))
    sweep[name] = row
    say(name, " ".join(f"{v:.1e}" for v in row))
# verdict: a correct backward has a V shape that dips below 1e-6 somewhere; bugs bottom out on a plateau
mins = {k: min(v) for k, v in sweep.items()}
say("min over eps:", {k: f"{v:.1e}" for k, v in mins.items()})
ok &= mins["correct"] < 1e-7 and all(mins[b] > 1e-4 for b in ("no_l2_grad", "scale_1pct", "no_relu_mask"))
say("PASS" if ok else "FAIL")
json.dump(dict(ok=bool(ok), results=results, eps=eps_list, sweep=sweep), open(HERE / "logs" / "gradcheck.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in sweep.items():
    ax[0].loglog(eps_list, v, "o-", label=k)
ax[0].axhline(1e-6, color="gray", ls=":"); ax[0].set_xlabel("finite-difference eps"); ax[0].set_ylabel("median relative error")
ax[0].set_title("eps sweep: noise gives a V, a bug gives a floor"); ax[0].legend(fontsize=8); ax[0].invert_xaxis()
lab = [f"d{r['depth']} {r['kind']}" + (" drop" if r["dropout"] else "") for r in results]
ax[1].barh(range(len(results)), [max(r["max"], 1e-16) for r in results]); ax[1].set_xscale("log"); ax[1].set_yticks(range(len(results)))
ax[1].set_yticklabels(lab, fontsize=7); ax[1].axvline(1e-5, color="r", ls=":"); ax[1].set_title("max rel error per config (best eps)")
plt.tight_layout(); plt.savefig(HERE / "figures" / "gradcheck_summary.png", dpi=120)
sys.exit(0 if ok else 1)
