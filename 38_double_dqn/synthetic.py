"""The paper's synthetic overestimation demos (arXiv:1509.06461, Fig 1 and Fig 2). No training, numpy only.
Fig 1: m actions, all true values V* = 0, estimate errors N(0,1); second independent set for the double estimate.
Fig 2: 10 actions, polynomial fits to the true value at integer states in [-6,6], each action missing two adjacent integers."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from math import erf

smoke = "--smoke" in sys.argv; sfx = "-smoke" if smoke else ""
SEEDS, REPS = (1, 3) if smoke else (30, 100)
MS = [2 ** k for k in range(1, 4 if smoke else 11)]


def exact_emax(m):
    x = np.linspace(-10, 10, 200001)
    pdf = np.exp(-x * x / 2) / np.sqrt(2 * np.pi); cdf = 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    return float((x * m * pdf * cdf ** (m - 1)).sum() * (x[1] - x[0]))


def fig1():
    rows = []
    for m in MS:
        S, D = [], []
        for seed in range(SEEDS):
            r = np.random.default_rng([seed, m]); q, q2 = r.standard_normal((REPS, m)), r.standard_normal((REPS, m))
            S.append(q.max(1)); D.append(q2[np.arange(REPS), q.argmax(1)])
        S, D = np.concatenate(S), np.concatenate(D)
        rows.append(dict(m=m, n=len(S), single=float(S.mean()), single_se=float(S.std(ddof=1) / len(S) ** 0.5),
                         exact=exact_emax(m), double=float(D.mean()), double_se=float(D.std(ddof=1) / len(D) ** 0.5)))
    x = np.arange(len(rows))
    plt.figure(figsize=(8, 4.5))
    plt.bar(x - 0.2, [r["single"] for r in rows], 0.4, color="#d9622b", label="max_a Q(s,a) - V*")
    plt.bar(x + 0.2, [r["double"] for r in rows], 0.4, color="#2b6fd9", label="Q'(s, argmax_a Q(s,a)) - V*")
    plt.plot(x, [r["exact"] for r in rows], "k.--", label="exact E[max of m N(0,1)]")
    plt.xticks(x, MS); plt.xlabel("number of actions"); plt.ylabel("error"); plt.legend()
    plt.title(f"Fig 1: bias of one update, {SEEDS * REPS} repetitions"); plt.tight_layout()
    plt.savefig(f"figures/synth_fig1{sfx}.png", dpi=130); plt.close()
    return rows


def fig2():
    cases = [("sin(s), degree 6", np.sin, 6, 0.61), ("2exp(-s^2), degree 6", lambda s: 2 * np.exp(-s ** 2), 6, 0.47),
             ("2exp(-s^2), degree 9", lambda s: 2 * np.exp(-s ** 2), 9, 3.35)]
    states, grid, rows = np.arange(-6, 7), np.linspace(-6, 6, 1201), []
    fig, axs = plt.subplots(3, 3, figsize=(14, 10))
    for i, (name, f, deg, paper) in enumerate(cases):
        Q, samples = [], []
        for a in range(10):
            xs = states[(states != -5 + a) & (states != -4 + a)]; samples.append(xs)
            Q.append(np.polynomial.Polynomial.fit(xs, f(xs), deg)(grid))
        Q = np.stack(Q); v = f(grid); best = Q.argmax(0)
        single = Q.max(0) - v
        double = Q[(best + 5) % 10, np.arange(len(grid))] - v  # second estimator of a_i = samples of a_{i+-5} (paper footnote 2)
        rows.append(dict(case=name, paper_single=paper, single=float(single.mean()), double=float(double.mean()),
                         frac_states_single_positive=float((single > 0).mean()), double_abs_mean=float(np.abs(double).mean())))
        a0, a1, a2 = axs[i]
        a0.plot(grid, v, color="purple"); a0.plot(grid, Q[1], color="green"); a0.plot(samples[1], f(samples[1]), "g.")
        for q in Q: a1.plot(grid, q, color="green", lw=0.6)
        a1.plot(grid, Q.max(0), "k--")
        a2.plot(grid, single, color="#d9622b", label=f"max Q - V*, mean {single.mean():+.2f}")
        a2.plot(grid, double, color="#2b6fd9", label=f"double - V*, mean {double.mean():+.2f}"); a2.legend(fontsize=8)
        a0.set_ylabel(name)
        for ax in (a0, a1): ax.set_ylim(min(v.min(), -0.5) - 1.5, v.max() + 3)
    for ax, t in zip(axs[0], ["true value and one estimate", "all estimates and max", "bias by state"]): ax.set_title(t)
    plt.tight_layout(); plt.savefig(f"figures/synth_fig2{sfx}.png", dpi=110); plt.close()
    return rows


out = dict(seeds=SEEDS, reps=REPS, fig1=fig1(), fig2=fig2())
json.dump(out, open(f"logs/synthetic{sfx}.json", "w"), indent=1)
for r in out["fig1"] + out["fig2"]: print(r)
