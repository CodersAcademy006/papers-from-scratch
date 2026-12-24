"""Figures from a saved generator: samples, style mixing grid (paper Fig 3 style), noise effect (Fig 5), truncation (Fig 8)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def grid(ims, nrow):
    ims = (np.clip(ims[:, 0], -1, 1) + 1) / 2; n, h, w = ims.shape; ncol = n // nrow
    return ims[:nrow * ncol].reshape(nrow, ncol, h, w).transpose(0, 2, 1, 3).reshape(nrow * h, ncol * w)


def save_samples(G, rng, path, n=64):
    z = rng.standard_normal((n, G.zdim)).astype(np.float32); x = G.synth([G.to_w(z)] * G.L)
    plt.figure(figsize=(5, 5)); plt.imshow(grid(x, 8), cmap="gray"); plt.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def save_mixing(G, rng, path, tag, nA=6, nB=6):
    zA = rng.standard_normal((nA, G.zdim)).astype(np.float32); zB = rng.standard_normal((nB, G.zdim)).astype(np.float32)
    wA, wB = G.to_w(zA), G.to_w(zB); noise = [rng.standard_normal((1, 1, hw, hw)).astype(np.float32).repeat(nA * nB, 0) for hw in (4, 4, 8, 8, 16, 16)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.3))
    for a, (name, lay) in zip(ax, (("coarse (4x4) styles from B", (0, 1)), ("middle (8x8) from B", (2, 3)), ("fine (16x16) from B", (4, 5)))):
        ws = [np.repeat(wA, nB, 0) if k not in lay else np.tile(wB, (nA, 1)) for k in range(G.L)]   # row i = A_i, col j = B_j
        body = grid(G.synth(ws, noise), nA)
        a_img = grid(G.synth([wA] * G.L, [n[:nA] for n in noise]), nA)[:, :16 * 1]  # not used
        full = np.ones((16 * (nA + 1), 16 * (nB + 1)))
        full[16:, 16:] = body; full[16:, :16] = grid(G.synth([wA] * G.L, [n[:nA] for n in noise]), nA)
        full[:16, 16:] = grid(G.synth([wB] * G.L, [n[:nB] for n in noise]), 1)
        a.imshow(full, cmap="gray"); a.set_title(name, fontsize=9); a.axis("off")
    fig.suptitle(f"{tag}: style mixing (row = source A, column = source B, top row/left column = sources)"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_noise(G, rng, path, tag, n=4, draws=6):
    z = rng.standard_normal((n, G.zdim)).astype(np.float32); w = G.to_w(z); ims = np.stack([G.synth([w] * G.L) for _ in range(draws)])
    rows = [grid(ims[:, i], 1) for i in range(n)]; sd = ims.std(0)
    fig, ax = plt.subplots(n, 2, figsize=(9, 1.5 * n), gridspec_kw=dict(width_ratios=[draws, 1]))
    for i in range(n):
        ax[i, 0].imshow(rows[i], cmap="gray"); ax[i, 1].imshow(sd[i, 0], cmap="hot"); ax[i, 0].axis("off"); ax[i, 1].axis("off")
    ax[0, 0].set_title("same w, 6 noise draws", fontsize=8); ax[0, 1].set_title("per-pixel std", fontsize=8)
    fig.suptitle(tag, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_truncation(G, w_avg, rng, path, tag, psis=(1.0, 0.7, 0.4, 0.0), n=6):
    z = rng.standard_normal((n, G.zdim)).astype(np.float32); w = G.to_w(z); noise = [rng.standard_normal((n, 1, hw, hw)).astype(np.float32) for hw in (4, 4, 8, 8, 16, 16)]
    rows = [grid(G.synth([w_avg + p * (w - w_avg)] * G.L, noise), 1) for p in psis]
    plt.figure(figsize=(6, 4)); plt.imshow(np.concatenate(rows, 0), cmap="gray"); plt.yticks([8 + 16 * i for i in range(len(psis))], [f"psi={p}" for p in psis]); plt.xticks([])
    plt.title(f"{tag}: truncation toward mean w", fontsize=9); plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
