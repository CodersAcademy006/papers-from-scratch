"""
Eq. (1) of arXiv:2010.11929 -- the entire image-specific part of ViT.

    z_0 = [ x_class ; x_p^1 E ; ... ; x_p^N E ] + E_pos
          E     in R^((P^2 C) x D)
          E_pos in R^((N+1) x D)

Three separate learned things live here, and the paper is specific about
each: a single projection E shared by every patch, a learned class token
(BERT's [class], Section 3.1), and position embeddings with N+1 rows so
the class token is positioned too.

Section 3.1 chooses 1-D position embeddings deliberately: "We use standard
learnable 1D position embeddings, since we have not observed significant
performance gains from using more advanced 2D-aware position embeddings
(Appendix D.4)." Appendix D.4 / Table 8 is the ablation that statement
rests on, so all three of its variants are implemented here behind
`pos_mode` -- "none", "1d", "2d" -- and compared in
run_pos_embed_ablation.py rather than taken on faith.

The 2-D variant follows Appendix D.4's description exactly: "two sets of
embeddings are learned, each for one of the axes, X-embedding, and
Y-embedding, each with size D/2. Then, based on the coordinate on the path
in the input, we concatenate the X and Y embedding to get the final
positional embedding for that patch." The paper does not say what position
the class token gets in the 2-D case (it has no grid coordinate), so it is
given its own free D-vector here; flagged in JOURNAL.md entry 4 as a
judgment call, not a paper value.

Eq. (1) shows no bias on E, so there is none here, unlike the usual
conv2d-with-bias implementation of patch embedding.
"""
import numpy as np


def patchify(x, P):
    """(B, C, H, W) -> (B, N, P*P*C) with N = (H/P)(W/P), raster order.

    Pure reshape/transpose, no copy of pixel values beyond the final
    contiguity copy -- this is the cheap half of why ViT costs less than a
    conv stem.
    """
    B, C, H, W = x.shape
    assert H % P == 0 and W % P == 0, "image size must divide by patch size"
    gh, gw = H // P, W // P
    # (B,C,gh,P,gw,P) -> (B,gh,gw,C,P,P) -> (B,N,C*P*P)
    out = x.reshape(B, C, gh, P, gw, P).transpose(0, 2, 4, 1, 3, 5)
    return np.ascontiguousarray(out).reshape(B, gh * gw, C * P * P)


def unpatchify_grad(dpatches, B, C, H, W, P):
    """Adjoint of patchify, used only by gradcheck (the model's input needs
    no gradient during training)."""
    gh, gw = H // P, W // P
    d = dpatches.reshape(B, gh, gw, C, P, P).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(d).reshape(B, C, H, W)


class PatchEmbedding:
    def __init__(self, img_size, patch_size, in_ch, D, pos_mode="1d", seed=0):
        rng = np.random.default_rng(seed)
        self.P = patch_size
        self.D = D
        self.in_ch = in_ch
        self.img_size = img_size
        self.grid = img_size // patch_size
        self.N = self.grid * self.grid
        self.pos_mode = pos_mode

        patch_dim = patch_size * patch_size * in_ch
        # Glorot/Xavier for the projection: the paper states no init scheme
        # (it lives in the released Flax code, not the text), so this is a
        # documented choice, see JOURNAL.md entry 4.
        lim = np.sqrt(6.0 / (patch_dim + D))
        self.E = rng.uniform(-lim, lim, size=(patch_dim, D))
        # Tokens are embeddings, not projections: small normal, as used for
        # embedding tables generally.
        self.cls = rng.normal(0, 0.02, size=(1, 1, D))

        if pos_mode == "1d":
            self.pos = rng.normal(0, 0.02, size=(1, self.N + 1, D))
        elif pos_mode == "2d":
            assert D % 2 == 0, "2-D position embedding needs an even D"
            self.pos_x = rng.normal(0, 0.02, size=(self.grid, D // 2))
            self.pos_y = rng.normal(0, 0.02, size=(self.grid, D // 2))
            self.pos_cls = rng.normal(0, 0.02, size=(1, 1, D))
        elif pos_mode != "none":
            raise ValueError(f"unknown pos_mode {pos_mode!r}")

        self._zero_grads()

    def _zero_grads(self):
        self.dE = np.zeros_like(self.E)
        self.dcls = np.zeros_like(self.cls)
        if self.pos_mode == "1d":
            self.dpos = np.zeros_like(self.pos)
        elif self.pos_mode == "2d":
            self.dpos_x = np.zeros_like(self.pos_x)
            self.dpos_y = np.zeros_like(self.pos_y)
            self.dpos_cls = np.zeros_like(self.pos_cls)

    def _pos_table(self):
        """Materialize E_pos as (1, N+1, D) whatever the parameterization,
        so the forward pass is identical across the three ablation arms."""
        if self.pos_mode == "none":
            return None
        if self.pos_mode == "1d":
            return self.pos
        g, half = self.grid, self.D // 2
        # row index y, column index x, raster order -- matches patchify()
        px = np.tile(self.pos_x, (g, 1))                      # (N, D/2) x varies fastest
        py = np.repeat(self.pos_y, g, axis=0)                 # (N, D/2) y varies slowest
        grid_pos = np.concatenate([px, py], axis=1)[None]     # (1, N, D)
        return np.concatenate([self.pos_cls, grid_pos], axis=1)

    def forward(self, x):
        """x: (B, C, H, W) -> z_0: (B, N+1, D)."""
        B = x.shape[0]
        self.B = B
        self.patches = patchify(x, self.P)                    # (B, N, patch_dim)
        proj = self.patches @ self.E                          # x_p^i E
        z = np.concatenate([np.broadcast_to(self.cls, (B, 1, self.D)), proj], axis=1)
        pos = self._pos_table()
        if pos is not None:
            z = z + pos
        return z

    def backward(self, dz):
        """dz: (B, N+1, D). Returns dx only because gradcheck wants it."""
        if self.pos_mode == "1d":
            self.dpos = dz.sum(axis=0, keepdims=True)
        elif self.pos_mode == "2d":
            self.dpos_cls = dz[:, :1].sum(axis=0, keepdims=True)
            dgrid = dz[:, 1:].sum(axis=0)                     # (N, D)
            g, half = self.grid, self.D // 2
            dx_half = dgrid[:, :half].reshape(g, g, half)     # (y, x, D/2)
            dy_half = dgrid[:, half:].reshape(g, g, half)
            self.dpos_x = dx_half.sum(axis=0)                 # sum over y
            self.dpos_y = dy_half.sum(axis=1)                 # sum over x

        self.dcls = dz[:, :1].sum(axis=0, keepdims=True)
        dproj = dz[:, 1:]                                     # (B, N, D)
        pd = self.patches.shape[-1]
        self.dE = self.patches.reshape(-1, pd).T @ dproj.reshape(-1, self.D)
        dpatches = dproj @ self.E.T
        return unpatchify_grad(dpatches, self.B, self.in_ch,
                               self.img_size, self.img_size, self.P)

    def params(self):
        p = {"E": self.E, "cls": self.cls}
        if self.pos_mode == "1d":
            p["pos"] = self.pos
        elif self.pos_mode == "2d":
            p.update({"pos_x": self.pos_x, "pos_y": self.pos_y, "pos_cls": self.pos_cls})
        return p

    def grads(self):
        g = {"E": self.dE, "cls": self.dcls}
        if self.pos_mode == "1d":
            g["pos"] = self.dpos
        elif self.pos_mode == "2d":
            g.update({"pos_x": self.dpos_x, "pos_y": self.dpos_y, "pos_cls": self.dpos_cls})
        return g
