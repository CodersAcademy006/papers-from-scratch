"""
Section 4.5, "Inspecting Vision Transformer": the three analyses the paper
runs on a trained model, reproduced from a checkpoint written by train.py.

  Figure 7 left   -- principal components of the learned patch projection
                     E. The paper: "The components resemble plausible basis
                     functions for a low-dimensional representation of the
                     fine structure within each patch."
  Figure 7 centre -- cosine similarity between position embeddings. The
                     paper's claim is the interesting one, because the
                     embeddings are 1-D and know nothing about the grid:
                     "closer patches tend to have more similar position
                     embeddings. Further, the row-column structure appears;
                     patches in the same row/column have similar
                     embeddings."
  Figure 6        -- attention from the class token back to the image.

Each is a claim that can be judged by eye from the figure, which is why
they are rendered rather than summarized. Whether they hold at this
folder's data scale is a separate question from whether they hold at
JFT-300M scale, and JOURNAL.md answers it from these figures rather than
from the paper.

Usage: python inspect_model.py [--tag vit_main]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cifar_data
from vit import VisionTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
CKPTDIR = os.path.join(HERE, "checkpoints")


def load_model(tag):
    ck = np.load(os.path.join(CKPTDIR, f"{tag}.npz"), allow_pickle=True)
    cfg = json.loads(str(ck["__config__"]))
    model = VisionTransformer(img_size=32, patch_size=cfg["patch"], D=cfg["width"],
                              depth=cfg["depth"], n_heads=cfg["heads"], mlp_ratio=4,
                              p_drop=0.0, pos_mode=cfg["pos_mode"], seed=cfg["seed"])
    params = model.params()
    for k in params:
        params[k][...] = ck[k]
    return model, cfg


def figure_embedding_filters(model, cfg, tag):
    """Figure 7 left: top principal components of E, shown as RGB patches."""
    P = cfg["patch"]
    E = model.embed.E                      # (P*P*C, D)
    Ec = E - E.mean(axis=1, keepdims=True)
    U, S, _ = np.linalg.svd(Ec, full_matrices=False)
    n_show = min(28, U.shape[1])

    fig, axes = plt.subplots(4, 7, figsize=(7.5, 4.6))
    for i, ax in enumerate(axes.ravel()):
        ax.set_xticks([]); ax.set_yticks([])
        if i >= n_show:
            ax.axis("off"); continue
        comp = U[:, i].reshape(3, P, P).transpose(1, 2, 0)
        comp = (comp - comp.min()) / max(1e-12, comp.max() - comp.min())
        ax.imshow(comp, interpolation="nearest")
        ax.set_title(f"{i + 1}", fontsize=6, pad=1.5)
    fig.suptitle("11 ViT - principal components of the learned patch projection E\n"
                 "(Figure 7 left; paper calls these 'plausible basis functions "
                 "for the fine structure within each patch')", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"embedding_filters_{tag}.png" if tag != "vit_main"
                       else "embedding_filters.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"wrote {out}")

    # explained variance is cheap and says how real the components are
    ev = (S ** 2) / max(1e-12, (S ** 2).sum())
    print(f"  top-5 explained variance: {np.round(ev[:5], 4).tolist()}")
    return ev


def figure_pos_embed_similarity(model, cfg, tag):
    """Figure 7 centre: cosine similarity of each patch's position embedding
    with every other patch's, laid out on the grid."""
    if cfg["pos_mode"] == "none":
        print("  no position embedding in this checkpoint, skipping")
        return
    g = model.embed.grid
    table = model.embed._pos_table()[0]     # (N+1, D)
    pos = table[1:]                         # patch positions only
    norm = pos / np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-12)
    sim = norm @ norm.T                     # (N, N)

    fig, axes = plt.subplots(g, g, figsize=(g * 0.78, g * 0.78))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(sim[i].reshape(g, g), vmin=-1, vmax=1, cmap="viridis")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("11 ViT - position-embedding cosine similarity "
                 f"(Figure 7 centre, {cfg['pos_mode']})\n"
                 "each tile: one patch's similarity to all patches, on the grid",
                 fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"pos_embed_similarity_{tag}.png" if tag != "vit_main"
                       else "pos_embed_similarity.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"wrote {out}")

    # Quantify the paper's claim instead of only eyeballing it: correlation
    # between embedding similarity and grid distance should be negative.
    ys, xs = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    c = np.stack([ys.ravel(), xs.ravel()], axis=1).astype(float)
    dist = np.linalg.norm(c[:, None] - c[None, :], axis=-1)
    off = ~np.eye(len(sim), dtype=bool)
    r = float(np.corrcoef(sim[off], dist[off])[0, 1])
    print(f"  corr(similarity, grid distance) = {r:+.4f} "
          f"(paper's claim implies clearly negative)")
    return r


def figure_attention_maps(model, cfg, tag, n_images=6):
    """Figure 6: what the class token looks at, per layer."""
    # X is already per-pixel mean-subtracted by the loader, so the "input"
    # column below is min-max rescaled for display only.
    _, _, X_test, _ = cifar_data.load_cifar10()
    x = X_test[:n_images]
    model.forward(x, train=False)
    g = model.embed.grid
    depth = len(model.blocks)

    raw = x - x.min()
    raw = raw / max(1e-12, raw.max())

    fig, axes = plt.subplots(n_images, depth + 1,
                             figsize=(1.5 * (depth + 1), 1.5 * n_images))
    for r in range(n_images):
        axes[r, 0].imshow(raw[r].transpose(1, 2, 0))
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("input", fontsize=8)
        for li, b in enumerate(model.blocks):
            # class-token row, patch columns, averaged over heads
            a = b.attn.A[r, :, 0, 1:].mean(axis=0).reshape(g, g)
            axes[r, li + 1].imshow(a, cmap="inferno")
            axes[r, li + 1].set_xticks([]); axes[r, li + 1].set_yticks([])
            if r == 0:
                axes[r, li + 1].set_title(f"layer {li}", fontsize=8)
    fig.suptitle("11 ViT - class-token attention to image patches, by layer "
                 "(Figure 6)\nhead-averaged attention weights, "
                 "brighter means attended more", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"attention_maps_{tag}.png" if tag != "vit_main"
                       else "attention_maps.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vit_main")
    args = ap.parse_args()
    os.makedirs(FIGDIR, exist_ok=True)

    model, cfg = load_model(args.tag)
    print(f"loaded {args.tag}: {json.dumps({k: cfg[k] for k in ('depth', 'width', 'heads', 'patch', 'pos_mode')})}")
    figure_embedding_filters(model, cfg, args.tag)
    figure_pos_embed_similarity(model, cfg, args.tag)
    figure_attention_maps(model, cfg, args.tag)


if __name__ == "__main__":
    main()
