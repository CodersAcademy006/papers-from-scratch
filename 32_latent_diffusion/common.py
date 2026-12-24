"""Shared bits: data prep, wandb start, grid image."""
import numpy as np
from mnist_data import load_mnist


def load_data(n=None):
    """Real MNIST, 28x28 zero-padded to 32x32 in [-1,1] (same preprocessing as 30_ddpm). Returns train (N,1,32,32), test, labels."""
    Xtr, ytr, Xte, yte = load_mnist()
    f = lambda X: np.pad(X.reshape(-1, 28, 28).astype(np.float32) * 2 - 1, ((0, 0), (2, 2), (2, 2)), constant_values=-1)[:, None]
    Xtr, Xte = f(Xtr), f(Xte)
    if n: Xtr, ytr = Xtr[:n], ytr[:n]
    return Xtr, ytr, Xte, yte


def grid(x, n=8):
    x = (np.clip(np.asarray(x)[:, 0], -1, 1) + 1) / 2; n = min(n, len(x)); r = len(x) // n
    return np.concatenate([np.concatenate(list(x[i * n:(i + 1) * n]), 1) for i in range(r)], 0)


def wb(a, group_name, name, cfg):
    if not a.wandb: return None
    import wandb; return wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="32_latent_diffusion", name=name, config=cfg)
