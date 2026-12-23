"""
Plots from logs/hist_<tag>.json (+ final_<tag>.json, checkpoints/<tag>.npz):
  curves_<tag>.png   losses, D(x)/D(G(z)), D accuracy, grad norms
  eval_<tag>.png     Parzen, NN-ratio, diversity, class entropy per epoch + final class histogram
  sheet_<tag>.png    contact sheet of fixed-z samples at chosen epochs
  nn_<tag>.png       generated samples next to their nearest training image (paper Fig. 2 style)
Usage: python figures.py TAG
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def main(tag):
    h = json.load(open(HERE / "logs" / f"hist_{tag}.json"))
    ep = [e["epoch"] for e in h]
    col = lambda k: [e[k] for e in h]
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.5))
    ax[0, 0].plot(ep, col("lossD"), label="D loss"); ax[0, 0].plot(ep, col("lossG"), label="G loss (used)")
    ax[0, 0].axhline(2 * np.log(2), color="gray", ls=":", label="2 ln2 (D at equilibrium)")
    ax[0, 0].set_title("losses (epoch mean)")
    ax[0, 1].plot(ep, col("Dx"), label="D(x) real"); ax[0, 1].plot(ep, col("DGz_d"), label="D(G(z)) in D step")
    ax[0, 1].plot(ep, col("DGz_g"), label="D(G(z)) in G step"); ax[0, 1].axhline(.5, color="gray", ls=":")
    ax[0, 1].set_title("discriminator outputs (train-mode, dropout on)")
    ax[1, 0].plot(ep, col("accD_real"), label="acc real"); ax[1, 0].plot(ep, col("accD_fake"), label="acc fake")
    ax[1, 0].plot(ep, col("eval_D_acc"), label="eval acc (dropout off, 1000+1000)")
    ax[1, 0].set_title("D accuracy")
    ax[1, 1].semilogy(ep, col("gnD"), label="|grad| D"); ax[1, 1].semilogy(ep, col("gnG"), label="|grad| G")
    ax[1, 1].set_title("gradient norms")
    for a in ax.flat:
        a.set_xlabel("epoch"); a.legend(frameon=False, fontsize=7); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"26_gan training: {tag}"); fig.tight_layout(); fig.savefig(HERE / "figures" / f"curves_{tag}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
    ax[0].errorbar(ep, col("parzen_ll"), yerr=col("parzen_se"), fmt="-o", ms=3); ax[0].set_title("Parzen test log-lik (n=2000, sigma by val CV)")
    ax[1].plot(ep, col("nn_ratio"), "-o", ms=3); ax[1].axhline(1, color="gray", ls=":"); ax[1].set_title("NN dist to train: samples / real test\n(<1 would mean memorising)")
    ax[2].plot(ep, col("pairwise_ratio"), "-o", ms=3); ax[2].axhline(1, color="gray", ls=":"); ax[2].set_title("mean pairwise dist, samples / real")
    ax[3].plot(ep, col("class_entropy"), "-o", ms=3); ax[3].plot(ep, [c / 10 for c in col("n_classes_hit")], "-o", ms=3, label="classes hit /10")
    ax[3].set_title("class entropy (1 = balanced)"); ax[3].legend(frameon=False, fontsize=7)
    ax[4].bar(range(10), h[-1]["class_hist"]); ax[4].axhline(.1, color="gray", ls=":"); ax[4].set_title(f"class histogram, epoch {ep[-1]}")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "figures" / f"eval_{tag}.png", dpi=140); plt.close(fig)

    pick = sorted(set([1, 2, 3, 5, 10, 20, 30, 45, ep[-1]]) & set(ep))
    fig, ax = plt.subplots(1, len(pick), figsize=(2.6 * len(pick), 3))
    for a, e in zip(np.atleast_1d(ax), pick):
        a.imshow(plt.imread(HERE / "figures" / f"samples_{tag}" / f"epoch_{e:03d}.png")); a.set_title(f"epoch {e}"); a.axis("off")
    fig.tight_layout(); fig.savefig(HERE / "figures" / f"sheet_{tag}.png", dpi=140); plt.close(fig)

    ck = HERE / "checkpoints" / f"{tag}.npz"
    if ck.exists():
        from mnist_data import load_mnist
        X = load_mnist()[0][:50000]
        z = np.load(ck); S, idx = z["S"][:20], z["nn_idx"][:20]
        fig, ax = plt.subplots(2, 20, figsize=(20, 2.3))
        for i in range(20):
            ax[0, i].imshow(S[i].reshape(28, 28), cmap="gray"); ax[1, i].imshow(X[idx[i]].reshape(28, 28), cmap="gray")
            ax[0, i].axis("off"); ax[1, i].axis("off")
        ax[0, 0].set_title("samples (top) and nearest training image (bottom)", loc="left", fontsize=8)
        fig.tight_layout(); fig.savefig(HERE / "figures" / f"nn_{tag}.png", dpi=120); plt.close(fig)
    print("saved figures for", tag)


if __name__ == "__main__":
    main(sys.argv[1])
