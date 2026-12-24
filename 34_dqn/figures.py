"""Plots from logs/*.json: Fig-2 style curves (return, avg max Q), replay vs no-replay ablation, Pong run, and a final-eval table."""
import glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def load(prefix):
    return [json.load(open(f))["hist"] for f in sorted(glob.glob(f"logs/{prefix}-s[0-9].json"))]


def band(ax, runs, key, label, c):
    n = min(len(r) for r in runs); x = [h["step"] for h in runs[0][:n]]
    A = np.array([[h[key] for h in r[:n]] for r in runs]); m = np.nanmean(A, 0)
    ax.plot(x, m, color=c, label=f"{label} (n={len(runs)})"); ax.fill_between(x, np.nanmin(A, 0), np.nanmax(A, 0), color=c, alpha=0.2)


V = {"cartpole-replay": ("replay (paper)", "#2a7f62"), "cartpole-noreplay": ("no replay", "#c0392b"), "cartpole-target": ("replay + target net (extra)", "#2c6fbb")}
R = {k: load(k) for k in V}
for key, yl, fn, log in (("train_ret_mean", "training episode return (mean per epoch)", "cartpole_return.png", False),
                         ("eval_ret_mean", "eval return, eps=0.05, 5 episodes", "cartpole_eval.png", False),
                         ("avg_max_q", "average max Q on held-out states", "cartpole_avg_max_q.png", True),
                         ("loss", "TD loss", "cartpole_loss.png", True)):
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (l, c) in V.items():
        if R[k]: band(ax, R[k], key, l, c)
    ax.set_xlabel("environment steps"); ax.set_ylabel(yl); ax.set_title("34 DQN CartPole: " + yl)
    if log: ax.set_yscale("log")
    ax.legend(); plt.tight_layout(); plt.savefig("figures/" + fn, dpi=130); plt.close()
fig, axs = plt.subplots(1, 2, figsize=(11, 4))   # paper Fig 2 layout: return left, avg max Q right
for k, (l, c) in V.items():
    if R[k]: band(axs[0], R[k], "train_ret_mean", l, c); band(axs[1], R[k], "avg_max_q", l, c)
axs[0].set_title("average training return"); axs[1].set_title("average max Q (held-out states)"); axs[1].set_yscale("log")
for a_ in axs: a_.set_xlabel("environment steps"); a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig2_style.png", dpi=130); plt.close()
P = glob.glob("logs/pong-replay-s0.json")
if P:
    h = json.load(open(P[0]))["hist"]; x = [r["step"] for r in h]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for a_, k in zip(axs, ("train_ret_mean", "avg_max_q", "loss")): a_.plot(x, [r[k] for r in h]); a_.set_title("Pong " + k); a_.set_xlabel("agent steps (x4 frames)")
    plt.tight_layout(); plt.savefig("figures/pong_run.png", dpi=130); plt.close()
rows = ["| variant | seeds | final eval return per seed | last-10-epoch train return (mean) | max avg-max-Q seen |", "|---|---|---|---|---|"]
for k, (l, _) in V.items():
    if R[k]:
        fin = [r[-1]["eval_ret_mean"] for r in R[k]]
        tr = [np.nanmean([h["train_ret_mean"] for h in r[-10:]]) for r in R[k]]
        mq = max(h["avg_max_q"] for r in R[k] for h in r)
        rows.append(f"| {l} | {len(R[k])} | {', '.join('%.0f' % f for f in fin)} | {np.mean(tr):.0f} | {mq:.0f} |")
open("logs/results_table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
