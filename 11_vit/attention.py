"""
Multihead self-attention, Appendix A of arXiv:2010.11929, Eq. (5)-(8):

    [q, k, v] = z U_qkv                   U_qkv in R^(D x 3 D_h)      (5)
    A         = softmax(q k^T / sqrt(D_h))                            (6)
    SA(z)     = A v                                                   (7)
    MSA(z)    = [SA_1(z); ...; SA_k(z)] U_msa   U_msa in R^(k D_h x D)(8)

with "D_h is typically set to D/k", which this implementation requires, so
k*D_h = D and U_msa is square.

Two details taken straight from the equations rather than from how
attention is usually coded: there are no bias terms on U_qkv or U_msa, and
the softmax temperature is 1/sqrt(D_h) -- the per-head width -- not
1/sqrt(D). Appendix B.1 also excludes the qkv-projection from dropout
("applied after every dense layer except for the qkv-projections"), so the
only dropout inside this block is after the U_msa output projection, and
there is no attention-matrix dropout at all.

This is the one place in the model with a term quadratic in sequence
length: A is (B, k, N, N). At the scale used here (N = 65) that is small,
which is exactly why patch size 4 rather than 16 was chosen for 32x32
inputs -- see JOURNAL.md entry 3.
"""
import numpy as np


def softmax_last(x):
    """Numerically-stable softmax over the last axis."""
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


class MultiHeadSelfAttention:
    def __init__(self, D, n_heads, p_drop=0.0, seed=0):
        assert D % n_heads == 0, "Eq. (8) needs D_h = D / k"
        rng = np.random.default_rng(seed)
        self.D = D
        self.h = n_heads
        self.dh = D // n_heads
        self.scale = 1.0 / np.sqrt(self.dh)
        self.p_drop = p_drop

        lim_qkv = np.sqrt(6.0 / (D + 3 * D))
        lim_o = np.sqrt(6.0 / (D + D))
        self.U_qkv = rng.uniform(-lim_qkv, lim_qkv, size=(D, 3 * D))
        self.U_msa = rng.uniform(-lim_o, lim_o, size=(D, D))
        self.dU_qkv = np.zeros_like(self.U_qkv)
        self.dU_msa = np.zeros_like(self.U_msa)
        self.rng = rng

    def _split(self, t, B, N):
        """(B, N, D) -> (B, h, N, dh)"""
        return t.reshape(B, N, self.h, self.dh).transpose(0, 2, 1, 3)

    def _merge(self, t, B, N):
        """(B, h, N, dh) -> (B, N, D)"""
        return t.transpose(0, 2, 1, 3).reshape(B, N, self.D)

    def forward(self, z, train=True):
        B, N, D = z.shape
        self.z = z
        qkv = z @ self.U_qkv                                   # Eq. (5)
        q, k, v = np.split(qkv, 3, axis=-1)
        q, k, v = (self._split(t, B, N) for t in (q, k, v))

        scores = q @ k.transpose(0, 1, 3, 2) * self.scale      # Eq. (6)
        A = softmax_last(scores)
        ctx = A @ v                                            # Eq. (7)
        out = self._merge(ctx, B, N) @ self.U_msa              # Eq. (8)

        if train and self.p_drop > 0:
            mask = (self.rng.random(out.shape) >= self.p_drop) / (1.0 - self.p_drop)
            out = out * mask
        else:
            mask = None

        self.cache = (q, k, v, A, ctx, mask, B, N)
        self.A = A  # kept for the attention-map figure
        return out

    def backward(self, dout):
        q, k, v, A, ctx, mask, B, N = self.cache
        if mask is not None:
            dout = dout * mask

        ctx_m = self._merge(ctx, B, N)
        self.dU_msa = ctx_m.reshape(-1, self.D).T @ dout.reshape(-1, self.D)
        dctx = self._split(dout @ self.U_msa.T, B, N)

        dA = dctx @ v.transpose(0, 1, 3, 2)
        dv = A.transpose(0, 1, 3, 2) @ dctx

        # softmax Jacobian, row-wise: dS = A * (dA - sum(dA * A))
        dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
        dq = (dscores @ k) * self.scale
        dk = (dscores.transpose(0, 1, 3, 2) @ q) * self.scale

        dqkv = np.concatenate([self._merge(t, B, N) for t in (dq, dk, dv)], axis=-1)
        self.dU_qkv = self.z.reshape(-1, self.D).T @ dqkv.reshape(-1, 3 * self.D)
        return dqkv @ self.U_qkv.T

    def params(self):
        return {"U_qkv": self.U_qkv, "U_msa": self.U_msa}

    def grads(self):
        return {"U_qkv": self.dU_qkv, "U_msa": self.dU_msa}
