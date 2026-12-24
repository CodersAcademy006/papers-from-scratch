"""
The MLP half of an encoder block (Eq. 3) plus the GELU non-linearity.

Section 3.1, one sentence: "The MLP contains two layers with a GELU
non-linearity." Width is not given in prose but Table 1 fixes it per
variant -- 3072 for D=768, i.e. 4D -- and that ratio is what this folder
holds at the reduced scale (JOURNAL.md entry 3).

Dropout placement follows Appendix B.1 literally: "Dropout, when used, is
applied after every dense layer except for the qkv-projections". Both
dense layers here are therefore followed by dropout.

GELU: the paper cites the non-linearity but not a formula. The exact form
is 0.5 x (1 + erf(x / sqrt(2))) and numpy ships no vectorized erf (scipy is
not a dependency of this repo, and math.erf through np.frompyfunc is a
Python-level loop over ~10^6 activations per batch, far too slow on CPU).
The tanh approximation from Hendrycks & Gimpel's own GELU paper is used
instead:

    GELU(x) ~= 0.5 x (1 + tanh( sqrt(2/pi) (x + 0.044715 x^3) ))

and its exact derivative is differentiated below, so the implementation is
self-consistent and gradcheck-able. Deviation recorded in JOURNAL.md.
"""
import numpy as np

_C = np.sqrt(2.0 / np.pi)


def gelu(x):
    inner = _C * (x + 0.044715 * x ** 3)
    return 0.5 * x * (1.0 + np.tanh(inner))


def gelu_grad(x):
    inner = _C * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    dinner = _C * (1.0 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * dinner


class Linear:
    """Dense layer over the last axis of a (B, N, in) tensor. Bias kept
    here -- unlike U_qkv/U_msa, Eq. (3) does not spell the MLP out, and a
    bias-free MLP is not what 'two layers with a GELU non-linearity'
    normally means."""

    def __init__(self, n_in, n_out, seed=0):
        rng = np.random.default_rng(seed)
        lim = np.sqrt(6.0 / (n_in + n_out))
        self.W = rng.uniform(-lim, lim, size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        flat_x = self.x.reshape(-1, self.W.shape[0])
        flat_dy = dy.reshape(-1, self.W.shape[1])
        self.dW = flat_x.T @ flat_dy
        self.db = flat_dy.sum(axis=0)
        return dy @ self.W.T

    def params(self):
        return {"W": self.W, "b": self.b}

    def grads(self):
        return {"W": self.dW, "b": self.db}


class Dropout:
    """Inverted dropout: scale at train time so the forward pass is the
    identity at eval time. Note this is NOT the convention of 02_dropout,
    which deliberately implemented the 2012 paper's own 'mean network'
    (halve the weights at test time); ViT is a 2020 paper and the inverted
    form is what its Flax implementation uses."""

    def __init__(self, p, seed=0):
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.mask = None

    def forward(self, x, train=True):
        if not train or self.p <= 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self.mask

    def backward(self, dy):
        return dy if self.mask is None else dy * self.mask


class MLP:
    """Eq. (3)'s MLP: Linear -> GELU -> Dropout -> Linear -> Dropout."""

    def __init__(self, D, hidden, p_drop=0.0, seed=0):
        self.fc1 = Linear(D, hidden, seed=seed)
        self.fc2 = Linear(hidden, D, seed=seed + 1)
        self.drop1 = Dropout(p_drop, seed=seed + 2)
        self.drop2 = Dropout(p_drop, seed=seed + 3)

    def forward(self, x, train=True):
        self.a = self.fc1.forward(x)
        h = self.drop1.forward(gelu(self.a), train)
        return self.drop2.forward(self.fc2.forward(h), train)

    def backward(self, dy):
        dh = self.fc2.backward(self.drop2.backward(dy))
        return self.fc1.backward(self.drop1.backward(dh) * gelu_grad(self.a))

    def params(self):
        return {f"fc1.{k}": v for k, v in self.fc1.params().items()} | \
               {f"fc2.{k}": v for k, v in self.fc2.params().items()}

    def grads(self):
        return {f"fc1.{k}": v for k, v in self.fc1.grads().items()} | \
               {f"fc2.{k}": v for k, v in self.fc2.grads().items()}
