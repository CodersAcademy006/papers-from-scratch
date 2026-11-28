"""
Appendix D.4 / Table 8 reproduced at this folder's scale: does position
information matter, and does the 1-D vs 2-D choice matter?

The paper's own numbers (ViT-B/16, ImageNet 5-shot linear):

    No Pos. Emb.    0.61382
    1-D Pos. Emb.   0.64206
    2-D Pos. Emb.   0.64001
    Rel. Pos. Emb.  0.64032

and the conclusion Section 3.1 draws from them: "We use standard learnable
1D position embeddings, since we have not observed significant performance
gains from using more advanced 2D-aware position embeddings."

Those absolute accuracies are unreachable here (different task, different
data scale, 400x fewer parameters). The ORDERING is the claim being
tested: dropping position information entirely should cost clearly more
than choosing 1-D over 2-D does. The relative-embedding arm is not
implemented -- it changes the attention logits rather than the input
embedding, which is a different mechanism, and it is listed as a gap in
JOURNAL.md.

Each arm is a full `train.py` run with everything but `--pos-mode` held
identical, including the seed, so the three models see the same batches in
the same order. All three use `--decoupled-wd`, the correction journal
entry 7 measured into place -- without it every arm simply reproduces that
entry's collapse to chance and the ablation measures nothing. (The first
launch of this script did exactly that, and is recorded in entry 9.)
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
LOGDIR = os.path.join(HERE, "logs")

EPOCHS = 15
TEST_SUBSET = 2000     # smaller eval split than the main run: three arms to pay for
MODES = ["none", "1d", "2d"]
COLORS = {"none": "#C62828", "1d": "#1565C0", "2d": "#2E7D32"}
PAPER_TABLE8 = {"none": 0.61382, "1d": 0.64206, "2d": 0.64001}


def run_arm(mode, extra=()):
    tag = f"posabl_{mode}"
    cmd = [sys.executable, os.path.join(HERE, "train.py"),
           "--tag", tag, "--pos-mode", mode,
           "--epochs", str(EPOCHS), "--test-subset", str(TEST_SUBSET),
           "--wandb-group", "11_vit_pos_ablation", "--decoupled-wd", *extra]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)
    with open(os.path.join(LOGDIR, f"history_{tag}.json")) as f:
        return json.load(f)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    results = {m: run_arm(m) for m in MODES}

    with open(os.path.join(LOGDIR, "pos_embed_ablation.json"), "w") as f:
        json.dump({m: {"history": r["history"]} for m, r in results.items()},
                  f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    for m in MODES:
        h = results[m]["history"]
        err = [100 * (1 - a) for a in h["test_acc"]]
        axes[0].plot(h["epoch"], err, color=COLORS[m], label=f"{m} position embedding")
        axes[1].plot(h["epoch"], h["train_loss"], color=COLORS[m], label=m)

    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("test error [%]")
    axes[0].set_title("test error by position-embedding variant")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("train cross-entropy")
    axes[1].set_title("training loss"); axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Final-error bar chart next to the paper's own Table 8 ordering. The two
    # y-scales measure different things on different tasks and are NOT
    # comparable in absolute terms -- only the ordering within each panel is.
    finals = [100 * (1 - max(results[m]["history"]["test_acc"])) for m in MODES]
    x = np.arange(len(MODES))
    axes[2].bar(x - 0.2, finals, width=0.38,
                color=[COLORS[m] for m in MODES], label="here: best test error [%]")
    ax3 = axes[2].twinx()
    ax3.bar(x + 0.2, [100 * PAPER_TABLE8[m] for m in MODES], width=0.38,
            color="#B0BEC5", label="paper Table 8: 5-shot accuracy [%]")
    axes[2].set_xticks(x); axes[2].set_xticklabels(MODES)
    axes[2].set_ylabel("this run: test ERROR [%], lower is better")
    ax3.set_ylabel("paper Table 8: ACCURACY [%], higher is better")
    ax3.set_ylim(55, 70)
    axes[2].set_title("ordering check, not a value comparison\n"
                      "(different task, data scale and metric direction)",
                      fontsize=9)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center")

    fig.suptitle("11 ViT - Appendix D.4 / Table 8 positional-embedding ablation, "
                 f"{EPOCHS} epochs, 5000-example CIFAR-10 subset, identical seed",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "pos_embed_ablation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

    print("\nbest test error by arm:")
    for m, e in zip(MODES, finals):
        print(f"  {m:<5} {e:.2f}%")


if __name__ == "__main__":
    main()
