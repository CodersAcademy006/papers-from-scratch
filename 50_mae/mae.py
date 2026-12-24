"""
Masked Autoencoder, He et al. arXiv:2111.06377, numpy with manual backward.

Pipeline (Section 3 + "Simple implementation"):
  patchify -> embed only the VISIBLE patches (random subset, per image)
  -> transformer encoder (no mask tokens) -> linear to decoder width
  -> append a shared learned mask token for every hidden slot, unshuffle
  -> add decoder pos-embed -> small transformer decoder -> linear to pixels
  -> MSE on the MASKED patches only, target = per-patch normalised pixels.

Position embeddings are fixed 2-D sin-cos (the paper's released code does the
same), so they carry no parameters and no gradient.

The transformer block (pre-LN MSA + MLP, residuals) is the ViT block from
11_vit/vit.py; layernorm.py / attention.py / mlp.py are verbatim copies.
"""
import numpy as np
from layernorm import LayerNorm
from attention import MultiHeadSelfAttention
from mlp import MLP, Linear


def patchify(x, P):
    B, C, H, W = x.shape
    g, h = H // P, W // P
    out = x.reshape(B, C, g, P, h, P).transpose(0, 2, 4, 1, 3, 5)
    return np.ascontiguousarray(out).reshape(B, g * h, C * P * P)


def unpatchify(p, C, H, W, P):
    B = p.shape[0]
    g, h = H // P, W // P
    d = p.reshape(B, g, h, C, P, P).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(d).reshape(B, C, H, W)


def sincos_2d(grid, D):
    """(grid*grid, D) fixed 2-D sin-cos table; half the width per axis."""
    assert D % 4 == 0
    def one(dim, pos):
        om = 1.0 / 10000 ** (np.arange(dim // 2) / (dim // 2))
        o = pos[:, None] * om[None]
        return np.concatenate([np.sin(o), np.cos(o)], axis=1)
    gy, gx = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    return np.concatenate([one(D // 2, gx.ravel().astype(float)),
                           one(D // 2, gy.ravel().astype(float))], axis=1)


class Block:
    def __init__(self, D, heads, seed):
        self.ln1 = LayerNorm(D)
        self.attn = MultiHeadSelfAttention(D, heads, p_drop=0.0, seed=seed)
        self.ln2 = LayerNorm(D)
        self.mlp = MLP(D, 4 * D, p_drop=0.0, seed=seed + 10)
        self.mods = (("ln1", self.ln1), ("attn", self.attn), ("ln2", self.ln2), ("mlp", self.mlp))

    def forward(self, z):
        z = self.attn.forward(self.ln1.forward(z), train=False) + z
        return self.mlp.forward(self.ln2.forward(z), train=False) + z

    def backward(self, dz):
        dz = dz + self.ln2.backward(self.mlp.backward(dz))
        return dz + self.ln1.backward(self.attn.backward(dz))

    def params(self):
        return {f"{n}.{k}": v for n, m in self.mods for k, v in m.params().items()}

    def grads(self):
        return {f"{n}.{k}": v for n, m in self.mods for k, v in m.grads().items()}


class MAE:
    def __init__(self, img=32, P=4, C=3, D=64, depth=3, heads=4,
                 dD=48, ddepth=2, dheads=4, seed=0):
        rng = np.random.default_rng(seed)
        self.img, self.P, self.C = img, P, C
        self.g = img // P
        self.N = self.g * self.g
        self.pd = P * P * C
        self.D, self.dD = D, dD
        self.cfg = dict(img=img, P=P, C=C, D=D, depth=depth, heads=heads,
                        dD=dD, ddepth=ddepth, dheads=dheads, seed=seed)
        self.pos_e = sincos_2d(self.g, D)
        self.pos_d = sincos_2d(self.g, dD)
        self.embed = Linear(self.pd, D, seed=seed + 1)
        self.blocks = [Block(D, heads, seed + 100 * (i + 1)) for i in range(depth)]
        self.ln_e = LayerNorm(D)
        self.dec_embed = Linear(D, dD, seed=seed + 2)
        self.mask_token = rng.normal(0, 0.02, size=(dD,))
        self.dmask_token = np.zeros_like(self.mask_token)
        self.dblocks = [Block(dD, dheads, seed + 1000 + 100 * (i + 1)) for i in range(ddepth)]
        self.ln_d = LayerNorm(dD)
        self.head = Linear(dD, self.pd, seed=seed + 3)

    # ---- encoder (visible subset only) ----
    def encode(self, patches, ids_keep):
        B = patches.shape[0]
        self._bidx = np.arange(B)[:, None]
        pv = patches[self._bidx, ids_keep]                          # (B, nk, pd)
        z = self.embed.forward(pv) + self.pos_e[ids_keep]
        for b in self.blocks:
            z = b.forward(z)
        return self.ln_e.forward(z)

    def encode_full(self, imgs):
        """Unmasked encoder pass for feature extraction (all N patches)."""
        p = patchify(imgs, self.P)
        ids = np.broadcast_to(np.arange(self.N), (p.shape[0], self.N))
        return self.encode(p, ids)

    # ---- decoder (visible tokens + mask tokens) ----
    def decode(self, enc, ids_keep):
        B, nk, _ = enc.shape
        x = self.dec_embed.forward(enc)
        full = np.broadcast_to(self.mask_token, (B, self.N, self.dD)).copy()
        full[self._bidx, ids_keep] = x                               # unshuffle
        self._ids_keep = ids_keep
        z = full + self.pos_d[None]
        for b in self.dblocks:
            z = b.forward(z)
        return self.head.forward(self.ln_d.forward(z))               # (B, N, pd)

    def forward(self, patches, ids_keep):
        return self.decode(self.encode(patches, ids_keep), ids_keep)

    def backward(self, dpred):
        dz = self.ln_d.backward(self.head.backward(dpred))
        for b in reversed(self.dblocks):
            dz = b.backward(dz)
        keep = np.zeros(dz.shape[:2], bool)
        keep[self._bidx, self._ids_keep] = True
        self.dmask_token = dz[~keep].sum(axis=0)                     # hidden slots only
        dx = dz[self._bidx, self._ids_keep]
        dz = self.ln_e.backward(self.dec_embed.backward(dx))
        for b in reversed(self.blocks):
            dz = b.backward(dz)
        self.embed.backward(dz)

    def params(self):
        out = {f"embed.{k}": v for k, v in self.embed.params().items()}
        for i, b in enumerate(self.blocks):
            out |= {f"enc{i}.{k}": v for k, v in b.params().items()}
        out |= {f"ln_e.{k}": v for k, v in self.ln_e.params().items()}
        out |= {f"dec_embed.{k}": v for k, v in self.dec_embed.params().items()}
        out["mask_token"] = self.mask_token
        for i, b in enumerate(self.dblocks):
            out |= {f"dec{i}.{k}": v for k, v in b.params().items()}
        out |= {f"ln_d.{k}": v for k, v in self.ln_d.params().items()}
        out |= {f"head.{k}": v for k, v in self.head.params().items()}
        return out

    def grads(self):
        out = {f"embed.{k}": v for k, v in self.embed.grads().items()}
        for i, b in enumerate(self.blocks):
            out |= {f"enc{i}.{k}": v for k, v in b.grads().items()}
        out |= {f"ln_e.{k}": v for k, v in self.ln_e.grads().items()}
        out |= {f"dec_embed.{k}": v for k, v in self.dec_embed.grads().items()}
        out["mask_token"] = self.dmask_token
        for i, b in enumerate(self.dblocks):
            out |= {f"dec{i}.{k}": v for k, v in b.grads().items()}
        out |= {f"ln_d.{k}": v for k, v in self.ln_d.grads().items()}
        out |= {f"head.{k}": v for k, v in self.head.grads().items()}
        return out

    def n_params(self):
        return sum(p.size for p in self.params().values())


def random_masking(B, N, ratio, rng):
    """Per-image random subset: argsort of noise, keep the first nk (paper's shuffle trick).
    Returns ids_keep (B, nk) and mask (B, N) with 1 = hidden."""
    nk = int(round(N * (1 - ratio)))
    ids_keep = np.argsort(rng.random((B, N)), axis=1)[:, :nk]
    mask = np.ones((B, N))
    mask[np.arange(B)[:, None], ids_keep] = 0.0
    return ids_keep, mask


def make_target(patches, norm):
    """Per-patch normalised pixels (paper Sec 3, 'Reconstruction target') or raw."""
    if not norm:
        return patches, None, None
    mu = patches.mean(axis=-1, keepdims=True)
    sd = np.sqrt(patches.var(axis=-1, keepdims=True) + 1e-6)
    return (patches - mu) / sd, mu, sd


def mae_loss(pred, target, mask):
    """Mean over masked patches of the per-patch MSE; returns loss and d loss / d pred."""
    per = ((pred - target) ** 2).mean(axis=-1)
    denom = mask.sum()
    loss = (per * mask).sum() / denom
    dpred = 2.0 * (pred - target) / pred.shape[-1] * (mask / denom)[..., None]
    return loss, dpred, per


class AdamW:
    """Paper Appendix A.1: AdamW, betas (0.9, 0.95), wd 0.05; decay only on weight matrices."""
    def __init__(self, params, betas=(0.9, 0.95), wd=0.05, eps=1e-8):
        self.b1, self.b2, self.wd, self.eps = *betas, wd, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, p in params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            if p.ndim >= 2:
                p -= lr * self.wd * p
            p -= lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total - warmup)))
