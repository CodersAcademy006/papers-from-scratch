"""
Diagnostic for the entry-7 collapse: the main 30-epoch run reached 21.35%
test accuracy by epoch 1, degraded from epoch 3 onward, and sat at exactly
10.00% (chance) and exactly ln(10) = 2.302585 loss from epoch 7 to the end.
Inspecting the saved checkpoint showed every weight matrix at a norm of
exactly 0.0, and the LayerNorm gains at 0.0037 against an initial 8.0.

The model was not diverging. It was being erased.

This script does not assume which ingredient erased it. It runs five short
configurations that differ in exactly one decision each, logs the total
parameter norm per epoch alongside the loss, and lets the curves say which
one is responsible:

  wd0.3_l2        the main run's recipe, literal Table 3 (expected to die)
  wd0.3_decoupled same decay, AdamW-style decoupled update
  wd0.3_nodecaynorm   same decay, but LayerNorm gains/biases/tokens exempt
  wd0.03_l2       decay cut 10x, everything else identical
  wd0.0           no decay at all, the control

Each arm is a real train.py run with the same seed, so all five see the
same batches in the same order. Five arms at 4 epochs, evaluating on 2000
test images, cost about 8 minutes total on this machine.

Figure: figures/weight_decay_investigation.png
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
ROOT = os.path.dirname(HERE)
FIGDIR = os.path.join(ROOT, "figures")
LOGDIR = os.path.join(ROOT, "logs")

EPOCHS = 4
ARMS = [
    ("wd0.3_l2", ["--weight-decay", "0.3"], "#C62828"),
    ("wd0.3_decoupled", ["--weight-decay", "0.3", "--decoupled-wd"], "#EF6C00"),
    ("wd0.3_nodecaynorm", ["--weight-decay", "0.3", "--no-decay-norm"], "#6A1B9A"),
    ("wd0.03_l2", ["--weight-decay", "0.03"], "#1565C0"),
    ("wd0.0", ["--weight-decay", "0.0"], "#2E7D32"),
]


def run_arm(tag, extra):
    cmd = [sys.executable, os.path.join(ROOT, "train.py"),
           "--tag", f"wdinv_{tag}", "--epochs", str(EPOCHS),
           "--test-subset", "2000", "--wandb-group", "11_vit_wd_investigation",
           *extra]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    with open(os.path.join(LOGDIR, f"history_wdinv_{tag}.json")) as f:
        return json.load(f)["history"]


def main():
    results = {tag: run_arm(tag, extra) for tag, extra, _ in ARMS}
    with open(os.path.join(LOGDIR, "weight_decay_investigation.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for tag, _, color in ARMS:
        h = results[tag]
        axes[0].plot(h["epoch"], h["train_loss"], color=color, label=tag)
        axes[1].plot(h["epoch"], h["param_norm"], color=color, label=tag)
        axes[2].plot(h["epoch"], [100 * (1 - a) for a in h["test_acc"]],
                     color=color, label=tag)

    axes[0].axhline(np.log(10), color="#9E9E9E", ls=":", lw=1,
                    label="ln(10): uniform output")
    axes[0].set_ylabel("train cross-entropy"); axes[0].set_title("loss")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("parameter global norm")
    axes[1].set_title("are the weights being erased?")
    axes[2].axhline(90, color="#9E9E9E", ls=":", lw=1, label="chance")
    axes[2].set_ylabel("test error [%]"); axes[2].set_title("test error")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.25); ax.legend(fontsize=7)

    fig.suptitle("11 ViT - why the first 30-epoch run collapsed to chance: "
                 "one decision changed per arm, same seed, 4 epochs", fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "weight_decay_investigation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

    print(f"\n{'arm':<20}{'final loss':>12}{'param norm':>13}{'test err %':>12}")
    for tag, _, _ in ARMS:
        h = results[tag]
        print(f"{tag:<20}{h['train_loss'][-1]:>12.4f}{h['param_norm'][-1]:>13.3f}"
              f"{100 * (1 - h['test_acc'][-1]):>12.2f}")


if __name__ == "__main__":
    main()
