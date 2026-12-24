"""
Paper Figure 2 style: AEVB lower bound (train and test) vs training samples
evaluated, for Nz in {3, 5, 10, 20, 200}, 500 hidden units, real MNIST.
Wake-sleep baseline is NOT implemented (out of scope; see JOURNAL).

  python run_fig2.py --epochs 12 --lr 0.01      # trains all, then plots
  python run_fig2.py --plot-only                # re-plot from logs/history_nz*.json
Figure: figures/fig2_latent_dims.png ; table: logs/fig2_table.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import FIGDIR, LOGDIR, get_args, train

NZS = (3, 5, 10, 20, 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--nzs", type=int, nargs="*", default=list(NZS))
    ap.add_argument("--deadline-sec", type=float, default=540)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--plot-only", action="store_true")
    ar = ap.parse_args()
    tags = {nz: f"nz{nz}{ar.suffix}" for nz in ar.nzs}
    if not ar.plot_only:
        for nz, tag in tags.items():
            train(get_args(["--nz", str(nz), "--epochs", str(ar.epochs), "--lr", str(ar.lr),
                            "--tag", tag, "--deadline-sec", str(ar.deadline_sec)]))
    hs = {nz: json.load(open(os.path.join(LOGDIR, f"history_{t}.json"))) for nz, t in tags.items()}
    fig, ax = plt.subplots(1, len(hs), figsize=(3.2 * len(hs), 3.6), sharey=True)
    table = {}
    for a, (nz, h) in zip(ax, hs.items()):
        s = h["samples"][1:]
        a.semilogx(s, h["train_elbo"][1:], label="AEVB (train)")
        a.semilogx(s, h["test_elbo"][1:], label="AEVB (test)")
        a.set(title=f"MNIST, Nz={nz}", xlabel="# training samples evaluated", ylim=(-170, -80))
        table[nz] = dict(test_elbo=h["test_elbo"][-1], train_elbo=h["train_elbo"][-1],
                         active_units=h["active_units"][-1], test_kl=h["test_kl"][-1],
                         test_recon=h["test_recon"][-1], samples=h["samples"][-1])
    ax[0].set_ylabel("avg variational lower bound (nats)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig2_latent_dims.png"), dpi=140)
    json.dump(table, open(os.path.join(LOGDIR, "fig2_table.json"), "w"), indent=1)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
