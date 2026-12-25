"""Gradcheck, float64, central differences, against the TRUNCATED gradient (A.1.2). The numeric side feeds the recurrent
inputs y(t-1) as constants taken from the base pass (stop-gradient), exactly what A.1.2 sets to zero, so numeric and
analytic agree by construction when the code is right. Full-BPTT numerics would not match by design.
Checks: (1) per-tensor median relative error with an absolute floor, (2) eps sweep (V/U shape = real gradient, flat =
bug), (3) rtrl() with frozen weights == loss_grads() (the online per-step rule sums to the same gradient),
(4) two negative controls built by patching the source with a known bug; both MUST be caught."""
import sys, types
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import lstm as lstm_mod
from reber import embedded, onehot

FLOOR = 1e-8


def check(mod, eps_list=(1e-6,), n=25, seed=0):
    """returns {eps: {param: median rel err}} and the loss_grads / rtrl max abs diff"""
    r = np.random.default_rng(seed)
    net = mod.LSTM(7, 7, 3, 2, lambda b: -(b + 1), seed=1, wr=0.5)
    for k in net.p: assert net.p[k].dtype == np.float64
    seq = embedded(r); X = onehot(seq[:-1]); T_ = onehot(seq[1:])
    L, G, _ = net.loss_grads(X, T_)
    zfix = [c[0].copy() for c in net.cache]
    out = {}
    for e in eps_list:
        out[e] = {}
        for k, P in net.p.items():
            errs = []
            for _ in range(n):
                idx = tuple(r.integers(0, s) for s in P.shape); o = P[idx]
                P[idx] = o + e; Lp = net.loss_grads(X, T_, zfix)[0]
                P[idx] = o - e; Lm = net.loss_grads(X, T_, zfix)[0]; P[idx] = o
                nu = (Lp - Lm) / (2 * e); a = G[k][idx]
                errs.append(abs(nu - a) / max(abs(nu), abs(a), FLOOR))
            out[e][k] = float(np.median(errs))
    L2, G2, _ = mod.rtrl(net, X, T_)
    diff = max(float(np.abs(G[k] - G2[k]).max()) for k in G)
    return out, diff, abs(L - L2)


def patched(old, new):
    src = open("lstm.py").read(); assert src.count(old) >= 1, old
    m = types.ModuleType("bug"); exec(src.replace(old, new), m.__dict__); return m


if __name__ == "__main__":
    eps_list = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
    res, diff, ldiff = check(lstm_mod, eps_list)
    print("eps sweep, median rel err per param (rows = eps):")
    for e in eps_list: print("  %.0e " % e + " ".join("%s=%.1e" % (k, v) for k, v in res[e].items()))
    best = res[1e-6]
    for k, v in best.items():
        print("%-5s median %.2e" % (k, v)); assert v < 1e-6, k
    worst = [max(res[e].values()) for e in eps_list]
    assert worst[0] > 100 * min(worst) and worst[-1] > 100 * min(worst), "eps sweep is not V shaped"
    print("rtrl vs truncated-BPTT max abs grad diff %.2e, loss diff %.2e" % (diff, ldiff)); assert diff < 1e-10
    # negative controls: known bugs must be caught (some tensor median error > 1e-3 at the good eps)
    bugs = {"CEC error not accumulated (Ds reset each step)": ("Ds = Ds + dyc", "Ds = dyc"),
            "wrong g' factor (4-g^2)/2 in cell-input gradient": ("dnc = Ds * yin[self.blk] * (4 - gn ** 2) / 4",
                                                                "dnc = Ds * yin[self.blk] * (4 - gn ** 2) / 2")}
    ctrl = {}
    for name, (o, n_) in bugs.items():
        m = patched(o, n_)
        r_, d_, _ = check(m, (1e-6,))
        bad = max(r_[1e-6].values()); ctrl[name] = bad
        print("negative control [%s]: worst median err %.2e" % (name, bad)); assert bad > 1e-3, "bug not caught: " + name
    r_, d_, _ = check(patched("dSc += (yi * (4 - gn ** 2) / 4)", "dSc = (yi * (4 - gn ** 2) / 4)"), (1e-6,))
    print("negative control [rtrl recursion without carry]: rtrl-vs-BPTT diff %.2e" % d_); assert d_ > 1e-3
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].loglog(eps_list, worst, "o-", color="#2a7f62", label="LSTM (correct)")
    for name in ctrl:
        rb = check(patched(*bugs[name]), eps_list)[0]
        ax[0].loglog(eps_list, [max(rb[e].values()) for e in eps_list], "s--", label="bug: " + name[:28])
    ax[0].set_xlabel("eps"); ax[0].set_ylabel("worst median rel err"); ax[0].legend(fontsize=6); ax[0].set_title("eps sweep: V shape vs flat")
    ax[1].barh(list(best), list(best.values()), color="#2a7f62"); ax[1].set_xscale("log"); ax[1].axvline(1e-6, color="#555", ls="--")
    ax[1].set_xlabel("median relative error (eps 1e-6)"); ax[1].invert_yaxis(); ax[1].set_title("per tensor")
    plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130); print("PASS")
