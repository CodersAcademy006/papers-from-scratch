"""
Train the from-scratch ViT on CIFAR-10, with live Weights & Biases logging.

Recipe follows Table 3's from-scratch ViT-* row as closely as the reduced
scale allows (Adam, cosine decay after linear warmup, weight decay,
dropout 0.1, gradient clipping at global norm 1); the deviations that the
scale forces -- batch size, epoch count, base LR -- are command-line flags
with their paper values recorded in the help text and in JOURNAL.md.

Beyond the usual loss/accuracy curves this logs two quantities taken from
the paper's own analysis section, which cost one extra forward pass per
epoch and make the model's behaviour legible while it trains:

  * mean attention distance per layer (Section 4.5 / Figure 7 right):
    sum_j A_ij * ||pos_i - pos_j|| in pixels, i.e. how far across the
    image each layer actually looks. The paper's claim is that some heads
    attend globally even in the lowest layers, and that the distance grows
    with depth.
  * mean attention entropy per layer: not a paper metric, but the cheapest
    way to see whether attention is sharpening into something structured
    or staying uniform, which is the failure mode to watch for at this
    data scale.

Artifacts: figures/training_curve.png, figures/attention_distance.png,
logs/train_<tag>.log, checkpoints/<tag>.npz (used by inspect_model.py for
the Figure 6/7 reproductions).
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cifar_data
from optimizer import Adam, clip_by_global_norm, lr_schedule
from vit import VisionTransformer, softmax_cross_entropy

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
LOGDIR = os.path.join(HERE, "logs")
CKPTDIR = os.path.join(HERE, "checkpoints")

C_TRAIN, C_TEST, C_AUX = "#1565C0", "#C62828", "#2E7D32"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30,
                   help="paper: 300 (Table 3, ViT-* from scratch)")
    p.add_argument("--batch-size", type=int, default=64,
                   help="paper: 4096 (Table 3)")
    p.add_argument("--lr", type=float, default=3e-3,
                   help="paper: 3e-3 base LR (Table 3, ViT-* row)")
    p.add_argument("--weight-decay", type=float, default=0.3,
                   help="paper: 0.3 (Table 3, ViT-* row)")
    p.add_argument("--dropout", type=float, default=0.1,
                   help="paper: 0.1 (Table 3, ViT-* row)")
    p.add_argument("--warmup-frac", type=float, default=0.1,
                   help="paper: 10k steps of ~92k total, i.e. ~11%%")
    p.add_argument("--clip", type=float, default=1.0,
                   help="paper: gradient clipping at global norm 1")
    p.add_argument("--decoupled-wd", action="store_true",
                   help="AdamW-style decoupled decay instead of L2-in-gradient")
    p.add_argument("--no-decay-norm", action="store_true",
                   help="exclude LayerNorm gains/biases, all biases and the "
                        "class/position tokens from weight decay. The paper "
                        "states no exclusion list, so this is off by default")
    p.add_argument("--train-subset", type=int, default=5000,
                   help="same subset 08_vggnet and 09_resnet used")
    p.add_argument("--test-subset", type=int, default=10000)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--pos-mode", default="1d", choices=["1d", "2d", "none"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="vit_main")
    p.add_argument("--wandb-project", default="papers-from-scratch")
    p.add_argument("--wandb-group", default="11_vit")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--max-steps", type=int, default=0,
                   help="debug/timing only: stop after N optimizer steps")
    return p.parse_args()


def patch_centres(grid, patch):
    """Pixel coordinates of each patch centre, raster order."""
    ys, xs = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    c = np.stack([ys.ravel(), xs.ravel()], axis=1) * patch + patch / 2.0
    return c


def attention_stats(model, x, grid, patch):
    """Mean attention distance (Section 4.5) and entropy, per layer.

    Runs one eval forward pass and reads each block's retained attention
    matrix. Patch tokens only -- the class token has no image position, so
    including it in a distance would be meaningless.
    """
    model.forward(x, train=False)
    centres = patch_centres(grid, patch)
    dist = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    out = {}
    for li, b in enumerate(model.blocks):
        A = b.attn.A[:, :, 1:, 1:]                       # drop class token row/col
        A = A / np.maximum(A.sum(axis=-1, keepdims=True), 1e-12)
        out[f"attn_dist/layer{li}"] = float((A * dist).sum(axis=-1).mean())
        ent = -(A * np.log(np.maximum(A, 1e-12))).sum(axis=-1)
        out[f"attn_entropy/layer{li}"] = float(ent.mean())
    return out


def evaluate(model, X, y, batch=250):
    loss, correct = 0.0, 0
    for i in range(0, len(X), batch):
        xb, yb = X[i:i + batch], y[i:i + batch]
        logits = model.forward(xb, train=False)
        l, _ = softmax_cross_entropy(logits, yb)
        loss += l * len(xb)
        correct += int((logits.argmax(axis=1) == yb).sum())
    return loss / len(X), correct / len(X)


def main():
    args = parse_args()
    for d in (FIGDIR, LOGDIR, CKPTDIR):
        os.makedirs(d, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    X_train, y_train, X_test, y_test = cifar_data.load_cifar10()
    X_train, y_train = X_train[:args.train_subset], y_train[:args.train_subset]
    X_test, y_test = X_test[:args.test_subset], y_test[:args.test_subset]

    model = VisionTransformer(img_size=32, patch_size=args.patch, D=args.width,
                              depth=args.depth, n_heads=args.heads, mlp_ratio=4,
                              p_drop=args.dropout, pos_mode=args.pos_mode,
                              seed=args.seed)
    params = model.params()
    # Parameters excluded from weight decay when --no-decay-norm is set. The
    # paper gives no exclusion list (JOURNAL.md entry 7), so the default is
    # the literal reading: decay everything.
    no_decay = ("gamma", "beta", ".b", "cls", "pos", "pos_x", "pos_y") \
        if args.no_decay_norm else ()
    opt = Adam(params, lr=args.lr, weight_decay=args.weight_decay,
               decoupled=args.decoupled_wd, no_decay_keys=no_decay)

    steps_per_epoch = len(X_train) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_frac * total_steps)

    config = dict(vars(args), n_params=model.n_params(),
                  steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                  warmup_steps=warmup_steps, seq_len=model.embed.N + 1,
                  paper="arXiv:2010.11929", machine="Apple M5, CPU, numpy")

    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, group=args.wandb_group,
                         name=args.tag, config=config, reinit=True)
        print(f"wandb run: {run.url}")

    logf = open(os.path.join(LOGDIR, f"train_{args.tag}.log"), "w")

    def log_line(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log_line(json.dumps(config, default=str))
    log_line(f"{model.n_params()} parameters, sequence length {model.embed.N + 1}, "
             f"{steps_per_epoch} steps/epoch, {total_steps} total, "
             f"{warmup_steps} warmup")

    hist = {k: [] for k in ("epoch", "train_loss", "train_acc", "test_loss",
                            "test_acc", "grad_norm", "param_norm", "lr", "sec")}
    attn_hist = []
    step = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        perm = rng.permutation(len(X_train))
        run_loss, run_correct, run_seen, gn_sum, clipped = 0.0, 0, 0, 0.0, 0

        for bi in range(steps_per_epoch):
            idx = perm[bi * args.batch_size:(bi + 1) * args.batch_size]
            xb, yb = X_train[idx], y_train[idx]

            logits = model.forward(xb, train=True)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)

            grads = model.grads()
            gn = clip_by_global_norm(grads, args.clip)
            lr = lr_schedule(step, args.lr, warmup_steps, total_steps)
            opt.step(params, grads, lr=lr)

            run_loss += loss * len(xb)
            run_correct += int((logits.argmax(axis=1) == yb).sum())
            run_seen += len(xb)
            gn_sum += gn
            clipped += int(gn > args.clip)
            step += 1

            if run is not None and step % 10 == 0:
                run.log({"train/loss_step": loss, "train/lr": lr,
                         "train/grad_global_norm": gn, "step": step}, step=step)
            if args.max_steps and step >= args.max_steps:
                log_line(f"stopping early at {step} steps "
                         f"({(time.time() - t0) / step:.3f}s/step)")
                logf.close()
                if run is not None:
                    run.finish()
                return

        test_loss, test_acc = evaluate(model, X_test, y_test)
        # Total parameter norm: the quantity that exposed the entry-7 collapse,
        # and the cheapest possible guard against it recurring unnoticed.
        pnorm = float(np.sqrt(sum(float(np.sum(p * p)) for p in params.values())))
        stats = attention_stats(model, X_test[:128], model.embed.grid, args.patch)
        attn_hist.append(stats)
        dt = time.time() - t0

        hist["epoch"].append(epoch + 1)
        hist["train_loss"].append(run_loss / run_seen)
        hist["train_acc"].append(run_correct / run_seen)
        hist["test_loss"].append(test_loss)
        hist["test_acc"].append(test_acc)
        hist["grad_norm"].append(gn_sum / steps_per_epoch)
        hist["param_norm"].append(pnorm)
        hist["lr"].append(lr)
        hist["sec"].append(dt)

        log_line(f"epoch {epoch + 1:3d}/{args.epochs}  "
                 f"train_loss {run_loss / run_seen:.4f}  "
                 f"train_acc {run_correct / run_seen:.4f}  "
                 f"test_loss {test_loss:.4f}  test_acc {test_acc:.4f}  "
                 f"test_err {1 - test_acc:.4f}  "
                 f"grad_norm {gn_sum / steps_per_epoch:.3f}  "
                 f"param_norm {pnorm:.3f}  "
                 f"clipped {clipped}/{steps_per_epoch}  lr {lr:.2e}  {dt:.1f}s")

        if run is not None:
            run.log({"epoch": epoch + 1,
                     "train/loss": run_loss / run_seen,
                     "train/acc": run_correct / run_seen,
                     "test/loss": test_loss,
                     "test/acc": test_acc,
                     "test/err": 1 - test_acc,
                     "train/grad_norm_epoch_mean": gn_sum / steps_per_epoch,
                     "train/clipped_frac": clipped / steps_per_epoch,
                     "train/param_global_norm": pnorm,
                     "time/epoch_sec": dt,
                     **stats}, step=step)

    total = time.time() - t_start
    best = max(hist["test_acc"])
    log_line(f"done in {total / 60:.1f} min. final test_err "
             f"{1 - hist['test_acc'][-1]:.4f}, best test_err {1 - best:.4f}")

    np.savez(os.path.join(CKPTDIR, f"{args.tag}.npz"),
             **{k: v for k, v in params.items()},
             __config__=json.dumps(config, default=str))
    with open(os.path.join(LOGDIR, f"history_{args.tag}.json"), "w") as f:
        json.dump({"history": hist, "attention": attn_hist, "config": config},
                  f, indent=2, default=str)

    save_training_figure(hist, args)
    save_attention_figure(attn_hist, args)

    if run is not None:
        run.summary["final_test_err"] = 1 - hist["test_acc"][-1]
        run.summary["best_test_err"] = 1 - best
        run.summary["minutes"] = total / 60
        run.finish()


def save_training_figure(hist, args):
    ep = hist["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(ep, hist["train_loss"], color=C_TRAIN, label="train")
    axes[0].plot(ep, hist["test_loss"], color=C_TEST, label="test")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("loss"); axes[0].legend(); axes[0].grid(alpha=0.25)

    axes[1].plot(ep, [100 * (1 - a) for a in hist["train_acc"]], color=C_TRAIN,
                 label="train error")
    axes[1].plot(ep, [100 * (1 - a) for a in hist["test_acc"]], color=C_TEST,
                 label="test error")
    axes[1].axhline(56.13, color="#546E7A", ls="--", lw=1,
                    label="09_resnet, same subset (56.13%)")
    axes[1].axhline(90.0, color="#9E9E9E", ls=":", lw=1, label="chance (90%)")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("classification error [%]")
    axes[1].set_title("error"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.25)

    ax2 = axes[2]
    ax2.plot(ep, hist["grad_norm"], color=C_AUX, label="grad global norm (epoch mean)")
    ax2.axhline(args.clip, color="#546E7A", ls="--", lw=1,
                label=f"clip threshold {args.clip:g}")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("global gradient norm")
    ax2.set_title("gradient norm vs. Table 3's clip at 1")
    ax2b = ax2.twinx()
    ax2b.plot(ep, hist["param_norm"], color="#6A1B9A", ls="-.",
              label="parameter global norm")
    ax2b.set_ylabel("parameter global norm")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7); ax2.grid(alpha=0.25)

    fig.suptitle(f"11 ViT on CIFAR-10 ({args.train_subset} train examples, "
                 f"L={args.depth}, D={args.width}, {args.heads} heads, "
                 f"patch {args.patch}, pos={args.pos_mode})", fontsize=11)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"training_curve_{args.tag}.png"
                       if args.tag != "vit_main" else "training_curve.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def save_attention_figure(attn_hist, args):
    if not attn_hist:
        return
    ep = np.arange(1, len(attn_hist) + 1)
    layers = sorted(k for k in attn_hist[0] if k.startswith("attn_dist/"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("viridis")

    for i, k in enumerate(layers):
        c = cmap(i / max(1, len(layers) - 1) * 0.85)
        axes[0].plot(ep, [h[k] for h in attn_hist], color=c, label=f"layer {i}")
        axes[1].plot(ep, [h[k.replace("dist", "entropy")] for h in attn_hist],
                     color=c, label=f"layer {i}")

    axes[0].set_ylabel("mean attention distance [pixels]")
    axes[0].set_title("how far each layer looks (Section 4.5 / Figure 7 right)")
    axes[1].axhline(np.log(args.patch and (32 // args.patch) ** 2),
                    color="#9E9E9E", ls=":", lw=1, label="uniform attention")
    axes[1].set_ylabel("mean attention entropy [nats]")
    axes[1].set_title("is attention sharpening at all?")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"attention_distance_{args.tag}.png"
                       if args.tag != "vit_main" else "attention_distance.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
