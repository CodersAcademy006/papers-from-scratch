"""float64 gradcheck of the hand-written GAT backward on real Cora, plus an eps sweep that tells float noise / kinks from a real bug.
Run: python test_gradcheck.py   (writes logs/gradcheck.log, logs/gradcheck.json, figures/gradcheck_summary.png). Exit 1 on failure."""
import json, sys
from pathlib import Path
import numpy as np
import gat

HERE = Path(__file__).resolve().parent
(HERE / "logs").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
LOG = open(HERE / "logs" / "gradcheck.log", "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

X, G, y, split = gat.load_planetoid("cora")
tr = split["train"]
NAMES = ["W1", "a_src1", "a_dst1", "b1", "W2", "a_src2", "a_dst2", "b2"]


def make(mode, heads, p, bug=None, seed=0, pf=0.0):
    net = gat.GAT(X.shape[1], heads, 8, 7, G, np.random.default_rng(seed), mode, p, p, 5e-4, pf)
    net._bug = bug
    for i in (3, 7):  # biases start at 0, give them values so their gradients are tested away from the origin
        net.params[i] += np.random.default_rng(5).normal(0, 0.05, net.params[i].shape)
    return net


class Buggy(gat.GAT):
    """wrong backwards, to see what a real bug looks like in the eps sweep. Cache tweaks only touch backward, the loss uses the real forward."""
    kind = None
    def forward(self, X_, train=True):
        out = super().forward(X_, train)
        if self.kind == "lrelu_slope1":      # LeakyReLU derivative 1 on the negative side too
            for c in self.cache: c["z"] = np.abs(c["z"])
        if self.kind == "no_elu_deriv":      # forgot ELU'
            self.cache[0]["out"] = np.abs(self.cache[0]["out"])
        return out
    def backward(self, logits, y_, idx):
        g = super().backward(logits, y_, idx)
        if self.kind == "no_l2_grad":
            g = [gi - self.l2 * p if i % 4 != 3 else gi for i, (gi, p) in enumerate(zip(g, self.params))]
        elif self.kind == "scale_1pct":
            g[2] = g[2] * 1.01
        return g


def total(net, mask_seed):
    net.rng = np.random.default_rng(mask_seed)  # same dropout masks on every call
    out = net.forward(X, train=net.p_in > 0)
    ce, reg = net.loss(out, y, tr)
    return ce + reg


def check(net, n_samples, eps, mask_seed=123, rng=None, params=None):
    """returns {param name: array of relative errors}. best-of-eps per entry: a kink inside [w-eps, w+eps] (LeakyReLU, ELU, float rounding)
    spoils one eps, not all; a real bug is bad at every eps (see the sweep)."""
    rng = rng or np.random.default_rng(1)
    net.rng = np.random.default_rng(mask_seed)
    grads = net.backward(net.forward(X, train=net.p_in > 0), y, tr)
    errs = {}
    for pi, (name, P) in enumerate(zip(NAMES, net.params)):
        if params is not None and name not in params:
            continue
        flat = np.abs(grads[pi]).ravel()
        nz = np.flatnonzero(flat > 1e-9)
        if len(nz) == 0:  # uniform / gcn have no attention vectors
            continue
        pick = rng.choice(nz, min(n_samples, len(nz)), replace=False)
        e_list = []
        for k in pick:
            idx = np.unravel_index(k, P.shape)
            o, ana, best = P[idx], grads[pi][idx], np.inf
            for e_ in (eps if isinstance(eps, (list, tuple)) else [eps]):
                P[idx] = o + e_; fp = total(net, mask_seed)
                P[idx] = o - e_; fm = total(net, mask_seed)
                P[idx] = o
                num = (fp - fm) / (2 * e_)
                best = min(best, abs(num - ana) / max(abs(num) + abs(ana), 1e-6))  # abs floor so ~1e-7 grads do not trip on float noise
                if best < 1e-6:
                    break
            e_list.append(best)
        errs[name] = np.array(e_list)
    return errs


EPS = [1e-4, 1e-5, 1e-6]
results, ok = [], True
say("== gradcheck, real Cora, float64, central difference, eps in (1e-4, 1e-5, 1e-6) best-of, 8 sampled entries per parameter tensor ==")
CFGS = [("gat", 8, 0.0), ("gat", 1, 0.0), ("gat", 8, 0.6), ("gat", 1, 0.6), ("uniform", 8, 0.0), ("uniform", 8, 0.6), ("gcn", 8, 0.0), ("gcn", 8, 0.6)]
CFGS = [c + (0.0,) for c in CFGS] + [("gat", 8, 0.6, 0.6), ("gat", 1, 0.6, 0.6)]  # last two: with feature dropout
for mode, heads, p, pf in CFGS:
    errs = check(make(mode, heads, p, pf=pf), 8, EPS)
    allv = np.concatenate(list(errs.values()))
    r = dict(mode=mode, heads=heads, dropout=p, feat_dropout=pf, median=float(np.median(allv)), max=float(allv.max()), n=len(allv), ok=bool(allv.max() < 1e-5),
             per_param={k: float(v.max()) for k, v in errs.items()})
    results.append(r); ok &= r["ok"]
    say(f"{mode:8s} K={heads} dropout={p} feat={pf} median {r['median']:.1e} max {r['max']:.1e} n={r['n']} ok={r['ok']}", {k: f"{v:.0e}" for k, v in r["per_param"].items()}, "(fixed dropout masks)" if p else "")

say("== eps sweep, 8 heads gat, no dropout, entries of a_dst1 and W1 only: correct backward vs injected bugs ==")
eps_list = [10.0 ** -k for k in range(1, 13)]
sweep = {}
for name in ("correct", "no_softmax_term", "lrelu_slope1", "no_elu_deriv", "no_l2_grad", "scale_1pct"):
    row = []
    for eps in eps_list:
        net = Buggy(X.shape[1], 8, 8, 7, G, np.random.default_rng(0), "gat", 0.0, 0.0, 5e-4)
        net.kind = None if name == "correct" else name
        net._bug = name if name == "no_softmax_term" else None
        row.append(float(np.median(np.concatenate(list(check(net, 8, eps, rng=np.random.default_rng(2), params=["a_dst1", "W1"]).values())))))
    sweep[name] = row
    say(name, " ".join(f"{v:.1e}" for v in row))
mins = {k: min(v) for k, v in sweep.items()}
say("min over eps:", {k: f"{v:.1e}" for k, v in mins.items()})
ok &= mins["correct"] < 1e-7 and all(mins[b] > max(1e-6, 100 * mins["correct"]) for b in ("no_softmax_term", "lrelu_slope1", "no_elu_deriv", "no_l2_grad", "scale_1pct"))
say("PASS" if ok else "FAIL")
json.dump(dict(ok=bool(ok), results=results, eps=eps_list, sweep=sweep), open(HERE / "logs" / "gradcheck.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in sweep.items():
    ax[0].loglog(eps_list, v, "o-", label=k)
ax[0].axhline(1e-6, color="gray", ls=":"); ax[0].set_xlabel("finite-difference eps"); ax[0].set_ylabel("median relative error")
ax[0].set_title("eps sweep: noise gives a V, a bug gives a floor"); ax[0].legend(fontsize=8); ax[0].invert_xaxis()
lab = [f"{r['mode']} K={r['heads']}" + (" drop" if r["dropout"] else "") + (" +feat" if r["feat_dropout"] else "") for r in results]
ax[1].barh(range(len(results)), [max(r["max"], 1e-16) for r in results]); ax[1].set_xscale("log"); ax[1].set_yticks(range(len(results)))
ax[1].set_yticklabels(lab, fontsize=7); ax[1].axvline(1e-5, color="r", ls=":"); ax[1].set_title("max rel error per config (best eps)")
plt.tight_layout(); plt.savefig(HERE / "figures" / "gradcheck_summary.png", dpi=120)
sys.exit(0 if ok else 1)
