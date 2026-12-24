"""Figures + summary table from logs/{tag}_{config}_s{seed}.json. python figures.py local"""
import glob
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(tag):
    runs = {}
    for f in sorted(glob.glob(str(HERE / "logs" / f"{tag}_*_s*.json"))):
        if f.endswith("_results.json") or "_anchors" in f:
            continue
        d = json.load(open(f))
        if isinstance(d, dict) and "history" in d and d["history"]:
            runs.setdefault(d["cfg"], []).append(d["history"])
    return runs


def curve(hs, key):
    """mean/std over seeds of `key`, at the iterations where it was logged (eval keys are logged every eval_every iterations), common length."""
    hs = [[r for r in h if key in r] for h in hs]
    n = min(len(h) for h in hs)
    m = np.array([[r[key] for r in h[:n]] for h in hs])
    x = np.array([r["iter"] for r in hs[0][:n]])
    return x, m.mean(0), (m.std(0) if len(hs) > 1 else np.zeros(n))


def make(tag):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = load(tag)
    if not runs:
        print("no runs for tag", tag); return
    (HERE / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    for i, (key, ttl) in enumerate((("winrate_random", "vs random"), ("winrate_rollout", "vs UCT rollouts (100 sims)"), ("winrate_minimax4", "vs minimax depth 4"), ("elo", "Elo (BT fit, random = 0)"))):
        for c, hs in runs.items():
            x, m, s = curve(hs, key); ax[i].plot(x, m, "o-", ms=3, label=f"{c} (n={len(hs)})"); ax[i].fill_between(x, m - s, m + s, alpha=0.15)
        ax[i].set_title(ttl); ax[i].set_xlabel("iteration"); ax[i].grid(alpha=0.3)
        if i < 3:
            ax[i].set_ylim(-0.02, 1.02); ax[i].axhline(0.5, color="gray", ls=":")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / "figures" / f"{tag}_winrate_elo.png", dpi=130); plt.close()

    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    for i, (key, ttl) in enumerate((("loss_value", "value MSE"), ("loss_policy", "policy cross-entropy"), ("policy_entropy", "policy entropy of the net (nats)"), ("avg_plies", "self-play game length (plies)"))):
        for c, hs in runs.items():
            x, m, s = curve(hs, key); ax[i].plot(x, m, label=c)
        ax[i].set_title(ttl); ax[i].set_xlabel("iteration"); ax[i].grid(alpha=0.3)
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / "figures" / f"{tag}_losses.png", dpi=130); plt.close()

    # ablations at the last common iteration
    rows = []  # final = mean of the last 3 evaluations of each run (single evaluations are 8-20 games, too noisy), then mean over seeds
    for c, hs in runs.items():
        ev = [[r for r in h if "elo" in r][-3:] for h in hs]
        rows.append((c, len(hs), max(r["iter"] for r in hs[0]), *[np.mean([np.mean([r[k] for r in e]) for e in ev]) for k in ("winrate_random", "winrate_rollout", "winrate_minimax4", "elo")],
                     np.mean([e[-1]["elapsed_min"] for e in ev])))
    order = ["sims25", "sims50", "sims100", "sims50_nonoise"]
    rows.sort(key=lambda r: order.index(r[0]) if r[0] in order else 9)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.25
    for j, (k, nm) in enumerate(((3, "vs random"), (4, "vs rollout"), (5, "vs minimax4"))):
        ax[0].bar(np.arange(len(rows)) + (j - 1) * w, [r[k] for r in rows], w, label=nm)
    ax[0].set_xticks(range(len(rows))); ax[0].set_xticklabels([r[0] for r in rows], fontsize=8); ax[0].set_ylim(0, 1.05); ax[0].legend(); ax[0].set_title("win rate (score), mean of last 3 evals")
    ax[1].bar(range(len(rows)), [r[6] for r in rows]); ax[1].set_xticks(range(len(rows))); ax[1].set_xticklabels([r[0] for r in rows], fontsize=8); ax[1].set_title("Elo (random = 0), mean of last 3 evals")
    plt.tight_layout(); plt.savefig(HERE / "figures" / f"{tag}_ablations.png", dpi=130); plt.close()
    md = ["| config | seeds | iters | vs random | vs rollout | vs minimax4 | Elo | minutes |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.0f} | {r[7]:.1f} |" for r in rows]
    (HERE / "logs" / f"{tag}_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "local")
