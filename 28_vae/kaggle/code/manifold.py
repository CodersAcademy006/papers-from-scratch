"""
Paper Figure 4 / Appendix A: learned 2-D MNIST manifold. Train (or load) an
Nz=2 model, then decode a 20x20 grid of latent coordinates obtained by pushing a
uniform grid on (0,1)^2 through the inverse Gaussian CDF (so grid cells are
equiprobable under the prior). Also: encoder means coloured by digit label,
random prior samples from the Nz=20 model, and reconstructions.
Figures: manifold_2d.png, latent_scatter_2d.png, samples_nz20.png, reconstructions_nz20.png
"""
import argparse
import os
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mnist_data import load_mnist
from train import CKDIR, FIGDIR, get_args, train
from vae import VAE


def load_model(tag, nz, hidden):
    m = VAE(n_hidden=hidden, n_z=nz)
    ck = np.load(os.path.join(CKDIR, f"{tag}.npz"))
    for k in m.p:
        m.p[k] = ck[k]
    return m


def tile(imgs, rows, cols):
    return imgs.reshape(rows, cols, 28, 28).transpose(0, 2, 1, 3).reshape(rows * 28, cols * 28)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ar = ap.parse_args()
    suffix = "_smoke" if ar.smoke else ""
    tag = "nz2" + suffix
    if ar.retrain or not os.path.exists(os.path.join(CKDIR, f"{tag}.npz")):
        a = get_args(["--nz", "2", "--epochs", str(ar.epochs), "--lr", "0.02"] + (["--smoke"] if ar.smoke else []))
        a.tag = "nz2"          # train() appends _smoke itself
        train(a)
    m2 = load_model(tag, 2, 500)
    _, ytr, Xte, yte = load_mnist()

    n = 20
    inv = np.vectorize(NormalDist().inv_cdf)
    g = inv(np.linspace(0.025, 0.975, n))
    zz = np.array([[gx, gy] for gy in g[::-1] for gx in g])   # row 0 = top = large z2
    img = tile(m2.decode(zz), n, n)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(img, cmap="gray")
    ax.set(xticks=np.linspace(14, 20 * 28 - 14, 5), xticklabels=[f"{v:.1f}" for v in g[[0, 5, 10, 14, 19]]],
           yticks=[], title="learned 2-D MNIST manifold p(x|z), z on inverse-CDF grid")
    ax.set_xlabel("z1 (left to right, quantiles 2.5% to 97.5%); z2 bottom to top")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"manifold_2d{suffix}.png"), dpi=140)
    plt.close(fig)

    mu = m2.encode(Xte)[1]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    sc = ax.scatter(mu[:, 0], mu[:, 1], c=yte, cmap="tab10", s=3)
    ax.legend(*sc.legend_elements(), fontsize=7, loc="upper right", ncol=2, title="digit")
    ax.set(xlabel="mu_1", ylabel="mu_2", title="encoder means of 10k test images (Nz=2)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"latent_scatter_2d{suffix}.png"), dpi=140)
    plt.close(fig)

    p20 = os.path.join(CKDIR, f"nz20{suffix}.npz")
    if os.path.exists(p20):
        m20 = load_model(f"nz20{suffix}", 20, 500)
        rng = np.random.default_rng(0)
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.6))
        ax[0].imshow(tile(m20.decode(rng.normal(size=(100, 20))), 10, 10), cmap="gray")
        ax[0].set(title="Nz=20: 100 samples z ~ N(0,I) -> p(x|z) means", xticks=[], yticks=[])
        x = Xte[:50]
        rec = m20.decode(m20.encode(x)[1])
        pair = np.concatenate([x.reshape(5, 10, 784), rec.reshape(5, 10, 784)], axis=0).reshape(100, 784)
        ax[1].imshow(tile(pair, 10, 10), cmap="gray")
        ax[1].set(title="test images (odd rows) and reconstructions via mu (even rows)", xticks=[], yticks=[])
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"samples_reconstructions_nz20{suffix}.png"), dpi=140)
        plt.close(fig)
    else:
        print("no nz20 checkpoint; skipped samples figure")


if __name__ == "__main__":
    main()
