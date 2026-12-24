"""Figures + results table from logs/*.json. Paper Fig 3 style: estimated value (mean max Q) vs true discounted return of the
greedy policy, DQN vs Double DQN, plus bias and return curves. Mean +- std over seeds."""
import glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

runs = {}
for f in sorted(glob.glob("logs/*-s[0-9]*.json")):
    m = re.match(r"logs/(\w+)-(dqn|ddqn)-s(\d+)\.json", f)
    if m and "final_eval" in (d := json.load(open(f))): runs.setdefault((m[1], m[2]), []).append(d)
C = {"dqn": "#d9622b", "ddqn": "#2b6fd9"}; N = {"dqn": "DQN", "ddqn": "Double DQN"}
envs = sorted({k[0] for k in runs})


def band(ax, ds, key, algo, **kw):
    n = min(len(d["hist"]) for d in ds); x = [h["step"] for h in ds[0]["hist"][:n]]
    Y = np.array([[h[key] for h in d["hist"][:n]] for d in ds]); mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, mu, color=C[algo], label=f"{N[algo]} (n={len(ds)})", **kw); ax.fill_between(x, mu - sd, mu + sd, color=C[algo], alpha=0.18)


def grid(keys, titles, name):
    fig, axs = plt.subplots(len(envs), len(keys), figsize=(5 * len(keys), 3.6 * len(envs)), squeeze=False)
    for i, e in enumerate(envs):
        for j, (k, t) in enumerate(zip(keys, titles)):
            ax = axs[i, j]
            for al in ("dqn", "ddqn"):
                if (e, al) in runs: band(ax, runs[(e, al)], k, al)
            if k == "probe_bias": ax.axhline(0, color="#555", ls=":")
            ax.set_title(f"{e}: {t}"); ax.set_xlabel("env steps"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=120); plt.close()


grid(["probe_bias"], ["bias: max Q - true return"], "bias")
grid(["eval_ret_mean"], ["eval return (eps 0.05)"], "return")
grid(["avg_max_q"], ["avg max Q on fixed random-policy states"], "avg_max_q")
grid(["target_gap_dqn_minus_ddqn"], ["mean(y_DQN - y_Double) per batch"], "target_gap")
# Fig 3 style: estimate vs truth in one panel per env/algo
fig, axs = plt.subplots(len(envs), 2, figsize=(10, 3.6 * len(envs)), squeeze=False)
for i, e in enumerate(envs):
    for j, al in enumerate(("dqn", "ddqn")):
        ax = axs[i, j]
        if (e, al) in runs:
            band(ax, runs[(e, al)], "probe_maxq", al, ls="-"); ds = runs[(e, al)]; n = min(len(d["hist"]) for d in ds)
            Y = np.array([[h["probe_true_return"] for h in d["hist"][:n]] for d in ds]); x = [h["step"] for h in ds[0]["hist"][:n]]
            ax.plot(x, Y.mean(0), color="k", ls="--", label="true return of greedy policy")
        ax.set_title(f"{e}: {N[al]} estimate vs truth"); ax.set_xlabel("env steps"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/estimate_vs_truth.png", dpi=120); plt.close()

rows = ["| env | algo | seeds | final eval mean (100 eps) | final bias (max Q - true) | mean bias over 2nd half | frac states overestimated (2nd half) |", "|---|---|---|---|---|---|---|"]
for (e, al), ds in sorted(runs.items()):
    fe = np.mean([np.mean(d["final_eval"]) for d in ds]); fb = np.mean([d["hist"][-1]["probe_bias"] for d in ds])
    hb = np.mean([np.mean([h["probe_bias"] for h in d["hist"][len(d["hist"]) // 2:]]) for d in ds])
    of = np.mean([np.mean([h["probe_over_frac"] for h in d["hist"][len(d["hist"]) // 2:]]) for d in ds])
    rows.append(f"| {e} | {N[al]} | {len(ds)} | {fe:.1f} | {fb:.2f} | {hb:.2f} | {of:.2f} |")
open("logs/results_table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
