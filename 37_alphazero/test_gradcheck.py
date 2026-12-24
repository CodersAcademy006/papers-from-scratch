"""float64 gradcheck of the full loss (value MSE + policy cross-entropy + L2) over every parameter, eps sweep, negative controls.
Writes logs/gradcheck.json and figures/gradcheck_summary.png when run as a script."""
import json
import sys
from pathlib import Path
import numpy as np
from nn import Net

HERE = Path(__file__).resolve().parent
C = 1e-3  # L2 coefficient large enough that a wrong L2 gradient would show


def batch(seed=0, B=16):
    r = np.random.default_rng(seed)
    X = (r.random((B, 84)) < 0.3).astype(float)
    pi = r.dirichlet(np.ones(7), B); z = r.choice([-1.0, 0.0, 1.0], B)
    return X, pi, z


def num_grad(net, name, idx, X, pi, z, eps):
    w = net.p[name]; old = w[idx]
    w[idx] = old + eps; lp = net.loss_grads(X, pi, z, C)[0]
    w[idx] = old - eps; lm = net.loss_grads(X, pi, z, C)[0]
    w[idx] = old
    return (lp - lm) / (2 * eps)


def check(net, X, pi, z, eps, per=4, seed=1, bug=None):
    """max / median relative error of the analytic gradient on `per` random entries of every parameter tensor."""
    r = np.random.default_rng(seed)
    net.bug = bug
    _, _, g = net.loss_grads(X, pi, z, C)
    net.bug = None  # the numeric gradient always uses the correct loss value (bug only touches backward)
    errs = {}
    for k, w in net.p.items():
        e = []
        for _ in range(per):
            idx = tuple(int(r.integers(s)) for s in w.shape)
            gn = num_grad(net, k, idx, X, pi, z, eps)
            e.append(abs(g[k][idx] - gn) / max(abs(g[k][idx]) + abs(gn), 1e-8))
        errs[k] = max(e)
    return errs


def best_eps_check(net, X, pi, z, epss=(1e-4, 1e-5, 1e-6)):
    """relu kinks: an entry whose perturbation crosses a kink fails at one eps and passes at another; keep the best eps per tensor."""
    per = [check(net, X, pi, z, e) for e in epss]
    return {k: min(p[k] for p in per) for k in net.p}


def run():
    net, (X, pi, z) = Net(seed=0), batch()
    for k in net.p:  # biases start at 0 and some are exactly 0 after init; nudge so every tensor is tested away from the origin
        if k[0].islower():
            net.p[k] = net.p[k] + np.random.default_rng(5).normal(0, 0.1, net.p[k].shape)
    out = {"loss": net.loss_grads(X, pi, z, C)[1] | {"total": net.loss_grads(X, pi, z, C)[0]}}
    good = best_eps_check(net, X, pi, z)
    out["good"] = good
    print("max rel err per tensor (best of eps 1e-4/1e-5/1e-6):", {k: f"{v:.1e}" for k, v in good.items()})
    assert max(good.values()) < 1e-5, good
    sweep = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
    out["eps"] = sweep; out["sweep"] = {}
    for name, bug in (("correct", None), ("no_skip_grad", "no_skip_grad"), ("no_tanh_grad", "no_tanh_grad")):
        row = []
        for e in sweep:
            ers = check(net, X, pi, z, e, per=3, bug=bug)
            row.append(float(max(ers.values())))  # max over tensors: a wrong skip gradient only hits the tensors below it, a median would hide it
        out["sweep"][name] = row
        print(f"eps sweep, max rel err over tensors [{name}]:", " ".join(f"{v:.1e}" for v in row))
    bad = {b: max(check(net, X, pi, z, 1e-5, bug=b).values()) for b in ("no_skip_grad", "no_tanh_grad")}
    out["negative_control_max_err"] = bad
    print("negative controls (deliberately wrong backward) max rel err at eps 1e-5:", {k: f"{v:.1e}" for k, v in bad.items()})
    assert all(v > 1e-3 for v in bad.values()), "gradcheck cannot see a wrong backward"
    out["policy_head_only"] = max(v for k, v in good.items() if k in ("Wp", "bp"))
    out["value_head_only"] = max(v for k, v in good.items() if k in ("Wv1", "bv1", "Wv2", "bv2"))
    return out


def test_gradcheck():
    run()


if __name__ == "__main__":
    out = run()
    (HERE / "logs").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "logs" / "gradcheck.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, row in out["sweep"].items():
        ax[0].loglog(out["eps"], row, "o-", label=n)
    ax[0].set_xlabel("eps"); ax[0].set_ylabel("max relative error over tensors"); ax[0].legend(); ax[0].set_title("eps sweep + negative controls (float64)"); ax[0].invert_xaxis()
    ks = list(out["good"]); ax[1].bar(range(len(ks)), [max(out["good"][k], 1e-16) for k in ks]); ax[1].set_yscale("log")
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(ks, rotation=90, fontsize=7); ax[1].axhline(1e-5, color="r", ls="--"); ax[1].set_title("max rel err per tensor")
    plt.tight_layout(); plt.savefig(HERE / "figures" / "gradcheck_summary.png", dpi=130)
    print("PASS test_gradcheck")
