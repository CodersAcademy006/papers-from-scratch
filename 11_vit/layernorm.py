"""
Layer Normalization for sequence tensors, Ba/Kiros/Hinton arXiv:1607.06450.

Duplicated-and-adapted from 05_layernorm/ln_layer.py (self-contained-folder
convention). The only change is rank: 05's version normalizes a (batch,
features) matrix over axis=1, this one normalizes a (batch, tokens, D)
tensor over the last axis, i.e. every token of every image is normalized
independently over the D latent channels. The derivation is unchanged --
all sums simply move to axis=-1 and the "H" of Eq. (3) becomes D.

ViT needs this at four places per block-pair (Eq. 2, Eq. 3) plus once on
the final class-token output (Eq. 4), so it is the single most-used layer
in the model.
"""
import numpy as np


class LayerNorm:
    def __init__(self, D, eps=1e-5):
        self.eps = eps
        self.gamma = np.ones(D)
        self.beta = np.zeros(D)
        self.dgamma = np.zeros(D)
        self.dbeta = np.zeros(D)

    def forward(self, x):
        """x: (..., D). Statistics are per-row over the last axis."""
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)  # biased, divide by D, as in Eq. (3)
        std_inv = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mu) * std_inv
        self.cache = (x_hat, std_inv)
        return self.gamma * x_hat + self.beta

    def backward(self, dy):
        x_hat, std_inv = self.cache
        D = x_hat.shape[-1]

        # gamma/beta are shared across every token and every image, so their
        # gradients sum over all leading axes, not just the batch axis.
        lead = tuple(range(x_hat.ndim - 1))
        self.dgamma = np.sum(dy * x_hat, axis=lead)
        self.dbeta = np.sum(dy, axis=lead)

        dx_hat = dy * self.gamma
        # Same closed form as 05_layernorm, written in the compact grouping:
        # dx = std_inv/D * (D*dx_hat - sum(dx_hat) - x_hat*sum(dx_hat*x_hat))
        dx = (std_inv / D) * (
            D * dx_hat
            - dx_hat.sum(axis=-1, keepdims=True)
            - x_hat * (dx_hat * x_hat).sum(axis=-1, keepdims=True)
        )
        return dx

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}

    def grads(self):
        return {"gamma": self.dgamma, "beta": self.dbeta}
