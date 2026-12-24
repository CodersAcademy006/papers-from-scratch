"""
float64 gradchecks for the Neural ODE adjoint. Run: python test_gradcheck.py  (writes logs/gradcheck.json, figures/gradcheck_summary.png)
1. vjp / jvp of f against central differences, and the transpose identity <a, Jv> = <J^T a, v>.
2. backprop-through-solver (exact discrete) against central differences of the unrolled solver: must hit ~1e-9.
3. adjoint against central differences of the solver and against exact backprop, sweeping the step count K:
   error must shrink like h^1 (Euler) and h^4 (RK4). Adjoint != discrete gradient at finite h, so it is NOT expected to hit 1e-9 at small K.
4. central-difference eps sweep (U-shaped error: truncation vs round-off).
5. negative controls: wrong sign in the adjoint dynamics, and wrong time labels in the backward solve. Both must FAIL by orders of magnitude.
"""
import json, os, sys
import numpy as np
from odeint import Field, solve, adjoint_grad, backprop_grad

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
B, D, H = 4, 5, 7
F = Field(D, H)
th = F.init(rng, scale=1.0) + 0.3 * rng.standard_normal(F.n)  # nonzero biases too
z0 = rng.standard_normal((B, D))
W = rng.standard_normal((B, D))  # L = sum(W * z1) + 0.5*sum(z1^2): nonlinear in z1
T0, T1 = 0.0, 1.0
loss = lambda z1: float((W * z1).sum() + 0.5 * (z1 ** 2).sum())
dloss = lambda z1: W + z1
out, ok = {}, True


def check(name, val, tol):
    global ok
    good = val < tol
    ok &= good
    out[name] = {"value": float(val), "tol": tol, "pass": bool(good)}
    print(f"{'PASS' if good else 'FAIL'}  {name:55s} {val:.3e} (tol {tol:.0e})")


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def fd(fn, x, eps):
    g = np.zeros(x.size)
    for i in range(x.size):
        e = np.zeros(x.size); e[i] = eps
        g[i] = (fn(x + e.reshape(x.shape)) - fn(x - e.reshape(x.shape))) / (2 * eps)
    return g.reshape(x.shape)


# 1. f derivatives
t = 0.37; a = rng.standard_normal((B, D)); vz = rng.standard_normal((B, D)); vth = rng.standard_normal(F.n)
dz, g = F.vjp(th, z0, t, a)
check("vjp dz vs central diff", rel(dz, fd(lambda z: float((a * F.f(th, z, t)).sum()), z0, 1e-6)), 1e-8)
check("vjp dtheta vs central diff", rel(g, fd(lambda p: float((a * F.f(p, z0, t)).sum()), th, 1e-6)), 1e-8)
Jv = F.jvp(th, z0, t, vz, np.zeros(F.n)); Ju = F.jvp(th, z0, t, np.zeros_like(z0), vth)
check("jvp (z) vs central diff", rel(Jv, (F.f(th, z0 + 1e-6 * vz, t) - F.f(th, z0 - 1e-6 * vz, t)) / 2e-6), 1e-8)
check("jvp (theta) vs central diff", rel(Ju, (F.f(th + 1e-6 * vth, z0, t) - F.f(th - 1e-6 * vth, z0, t)) / 2e-6), 1e-8)
lhs = float((a * (Jv + Ju)).sum()); rhs = float((dz * vz).sum() + g @ vth)
check("<a,Jv> = <J^T a,v> identity", abs(lhs - rhs) / abs(lhs), 1e-12)


def grads(solver, K, **kw):
    """returns dict with backprop (a0, g) and adjoint (a0, g)."""
    z1, traj = solve(F, th, z0, T0, T1, K, solver, keep=True)
    a1 = dloss(z1)
    bp = backprop_grad(F, th, traj, a1, T0, T1, K, solver)
    _, aa0, ag = adjoint_grad(F, th, z1, a1, T0, T1, K, solver, **kw)
    return {"bp_a0": bp[0], "bp_g": bp[1], "adj_a0": aa0, "adj_g": ag}


# 2. exact backprop vs FD of the unrolled solver (the discrete function)
for solver in ["euler", "rk4"]:
    K = 6
    r = grads(solver, K)
    Lf = lambda p: loss(solve(F, p, z0, T0, T1, K, solver))
    Lz = lambda z: loss(solve(F, th, z, T0, T1, K, solver))
    check(f"backprop-thru-{solver} dtheta vs FD (K={K})", rel(r["bp_g"], fd(Lf, th, 1e-6)), 1e-8)
    check(f"backprop-thru-{solver} dz0 vs FD (K={K})", rel(r["bp_a0"], fd(Lz, z0, 1e-6)), 1e-8)

# 3. adjoint vs exact backprop / FD as K grows
Ks = [1, 2, 4, 8, 16, 32, 64, 128]
sweep = {}
for solver in ["euler", "rk4"]:
    e_bp, e_fd = [], []
    for K in Ks:
        r = grads(solver, K)
        e_bp.append(rel(r["adj_g"], r["bp_g"]))
        e_fd.append(rel(r["adj_g"], fd(lambda p: loss(solve(F, p, z0, T0, T1, K, solver)), th, 1e-6)))
    sweep[solver] = {"K": Ks, "adj_vs_backprop": e_bp, "adj_vs_fd": e_fd}
    sl = np.polyfit(np.log(1.0 / np.array(Ks[2:6])), np.log(e_bp[2:6]), 1)[0]
    out[f"slope_{solver}"] = float(sl)
    print(f"{solver}: adjoint vs backprop rel err", ["%.1e" % e for e in e_bp], f"slope in h = {sl:.2f}")
check("euler: |slope - 1| of adjoint-vs-backprop in h", abs(out["slope_euler"] - 1.0), 0.3)
check("rk4: |slope - 4| of adjoint-vs-backprop in h", abs(out["slope_rk4"] - 4.0), 1.0)
r128 = grads("rk4", 128)
check("rk4 K=128 adjoint dtheta vs backprop", rel(r128["adj_g"], r128["bp_g"]), 1e-8)
check("rk4 K=128 adjoint dz0 vs backprop", rel(r128["adj_a0"], r128["bp_a0"]), 1e-8)
check("rk4 K=128 adjoint dtheta vs central diff", sweep["rk4"]["adj_vs_fd"][-1], 1e-6)

# 4. eps sweep for central differences (rk4, K=32), on a random parameter subset
eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
r32 = grads("rk4", 32)
idx = rng.choice(F.n, 25, replace=False)
e_eps = []
for eps in eps_list:
    gfd = np.array([(loss(solve(F, th + eps * np.eye(F.n)[i], z0, T0, T1, 32, "rk4")) -
                     loss(solve(F, th - eps * np.eye(F.n)[i], z0, T0, T1, 32, "rk4"))) / (2 * eps) for i in idx])
    e_eps.append(rel(gfd, r32["bp_g"][idx]))
print("eps sweep vs exact backprop:", ["%.0e:%.1e" % (e, v) for e, v in zip(eps_list, e_eps)])
check("eps sweep best error (rk4 K=32, FD vs backprop)", min(e_eps), 1e-8)
out["eps_sweep"] = {"eps": eps_list, "rel_err": e_eps}

# 5. negative controls (adjoint, rk4, K=64); reference = exact backprop
ref = grads("rk4", 64)
good = rel(ref["adj_g"], ref["bp_g"])
bad_sign = rel(grads("rk4", 64, sign=+1.0)["adj_g"], ref["bp_g"])
bad_time = rel(grads("rk4", 64, reverse_time=False)["adj_g"], ref["bp_g"])
print(f"adjoint rel err: correct {good:.2e}, sign flipped {bad_sign:.2e}, time labels wrong {bad_time:.2e}")
check("control: correct adjoint is accurate", good, 1e-6)
check("control: sign flipped is detected (1e-1 / err < 1)", 1e-1 / max(bad_sign, 1e-300), 1.0)
check("control: wrong time labels detected (1e-2 / err < 1)", 1e-2 / max(bad_time, 1e-300), 1.0)
out["controls"] = {"correct": good, "sign_flipped": bad_sign, "wrong_time": bad_time}
out["sweep"] = sweep

# 6. whole model (stem + block + head, CE loss) vs central differences, every mode. Adjoint uses rk4 K=32 so its
#    discretisation error (~1e-9) is below the tolerance; the other modes are exact discrete gradients.
from model import Net
Xb = rng.random((6, 196)); yb = rng.integers(0, 10, 6)
for mode, solver, K, tol in [("resnet", "euler", 3, 1e-6), ("backprop", "rk4", 3, 1e-6), ("backprop", "euler", 4, 1e-6), ("adjoint", "rk4", 32, 1e-6)]:
    net = Net(mode, solver, K, D=6, H=5, seed=3)
    for p_ in net.params: p_ += 0.05 * rng.standard_normal(p_.shape)
    _, _, G = net.loss_grads(Xb, yb)
    worst = 0.0
    for p_, g_ in zip(net.params, G):
        flat = p_.reshape(-1)
        for i in rng.choice(flat.size, min(6, flat.size), replace=False):
            o = flat[i]; flat[i] = o + 1e-6; lp = net.loss_grads(Xb, yb)[0]; flat[i] = o - 1e-6; lm = net.loss_grads(Xb, yb)[0]; flat[i] = o
            worst = max(worst, abs((lp - lm) / 2e-6 - g_.reshape(-1)[i]) / (abs(g_.reshape(-1)[i]) + 1e-8))
    check(f"full model {mode}/{solver}/K={K}: worst rel err over sampled params", worst, tol)

os.makedirs(os.path.join(HERE, "logs"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "logs", "gradcheck.json"), "w"), indent=1)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    hh = 1.0 / np.array(Ks)
    for s, c in [("euler", "C0"), ("rk4", "C1")]:
        ax[0].loglog(hh, sweep[s]["adj_vs_backprop"], "o-", c=c, label=f"{s}: adjoint vs backprop")
        ax[0].loglog(hh, sweep[s]["adj_vs_fd"], "x--", c=c, alpha=.6, label=f"{s}: adjoint vs central diff")
    ax[0].loglog(hh, hh * 0.3, "k:", lw=.8, label="slope 1"); ax[0].loglog(hh, hh ** 4 * 0.3, "k-.", lw=.8, label="slope 4")
    ax[0].set(xlabel="step size h", ylabel="relative error of dL/dtheta", title="adjoint converges to the discrete gradient"); ax[0].legend(fontsize=7)
    ax[1].loglog(eps_list, e_eps, "o-"); ax[1].set(xlabel="central-diff eps", ylabel="rel err vs exact backprop", title="eps sweep (rk4 K=32)")
    ax[2].bar(["correct", "sign flipped", "wrong time"], [good, bad_sign, bad_time], color=["g", "r", "r"]); ax[2].set_yscale("log")
    ax[2].set(ylabel="rel err vs exact backprop", title="negative controls (rk4 K=64)")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "figures", "gradcheck_summary.png"), dpi=110)
except Exception as e:
    print("figure skipped:", e)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
