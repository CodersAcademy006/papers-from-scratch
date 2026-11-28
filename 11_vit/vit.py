"""
The Vision Transformer itself: Eq. (2), (3), (4) of arXiv:2010.11929 plus
the classification head of Section 3.1 / Appendix D.3.

    z'_l = MSA(LN(z_{l-1})) + z_{l-1}      (2)
    z_l  = MLP(LN(z'_l))    + z'_l         (3)
    y    = LN(z_L^0)                       (4)

Pre-LN, i.e. normalization inside the residual branch, which the paper
states directly: "Layernorm (LN) is applied before every block, and
residual connections after every block."

Head: "The classification head is implemented by an MLP with one hidden
layer at pre-training time and by a single linear layer at fine-tuning
time" (Section 3.1), with Appendix D.3 giving the non-linearity as tanh.
Nothing here is fine-tuned from a checkpoint, so the pre-training form
(Linear -> tanh -> Linear) is the one implemented.

Appendix B.1 puts one more dropout outside the blocks: "directly after
adding positional- to patch embeddings", i.e. on z_0.
"""
import numpy as np

from attention import MultiHeadSelfAttention
from layernorm import LayerNorm
from mlp import MLP, Dropout, Linear
from patch_embed import PatchEmbedding


class EncoderBlock:
    """One (Eq. 2, Eq. 3) pair."""

    def __init__(self, D, n_heads, mlp_hidden, p_drop=0.0, seed=0):
        self.ln1 = LayerNorm(D)
        self.attn = MultiHeadSelfAttention(D, n_heads, p_drop=p_drop, seed=seed)
        self.ln2 = LayerNorm(D)
        self.mlp = MLP(D, mlp_hidden, p_drop=p_drop, seed=seed + 10)

    def forward(self, z, train=True):
        z = self.attn.forward(self.ln1.forward(z), train) + z      # Eq. (2)
        return self.mlp.forward(self.ln2.forward(z), train) + z    # Eq. (3)

    def backward(self, dz):
        # Eq. (3): gradient flows through both the residual and the branch.
        dz = dz + self.ln2.backward(self.mlp.backward(dz))
        return dz + self.ln1.backward(self.attn.backward(dz))

    def params(self):
        out = {}
        for name, mod in (("ln1", self.ln1), ("attn", self.attn),
                          ("ln2", self.ln2), ("mlp", self.mlp)):
            out |= {f"{name}.{k}": v for k, v in mod.params().items()}
        return out

    def grads(self):
        out = {}
        for name, mod in (("ln1", self.ln1), ("attn", self.attn),
                          ("ln2", self.ln2), ("mlp", self.mlp)):
            out |= {f"{name}.{k}": v for k, v in mod.grads().items()}
        return out


class VisionTransformer:
    def __init__(self, img_size=32, patch_size=4, in_ch=3, n_classes=10,
                 D=64, depth=4, n_heads=4, mlp_ratio=4, p_drop=0.1,
                 pos_mode="1d", head_hidden=None, seed=0):
        self.embed = PatchEmbedding(img_size, patch_size, in_ch, D,
                                    pos_mode=pos_mode, seed=seed)
        self.drop0 = Dropout(p_drop, seed=seed + 1)  # Appendix B.1, on z_0
        self.blocks = [
            EncoderBlock(D, n_heads, D * mlp_ratio, p_drop=p_drop, seed=seed + 100 * (i + 1))
            for i in range(depth)
        ]
        self.ln_f = LayerNorm(D)                      # Eq. (4)
        head_hidden = head_hidden or D
        self.head1 = Linear(D, head_hidden, seed=seed + 7)
        self.head2 = Linear(head_hidden, n_classes, seed=seed + 8)
        self.config = dict(img_size=img_size, patch_size=patch_size, D=D,
                           depth=depth, n_heads=n_heads, mlp_ratio=mlp_ratio,
                           p_drop=p_drop, pos_mode=pos_mode,
                           n_classes=n_classes, head_hidden=head_hidden)

    def forward(self, x, train=True):
        z = self.drop0.forward(self.embed.forward(x), train)
        for b in self.blocks:
            z = b.forward(z, train)
        y = self.ln_f.forward(z[:, 0])                 # Eq. (4), class token only
        self.h_pre = self.head1.forward(y)
        self.h = np.tanh(self.h_pre)                   # Appendix D.3
        return self.head2.forward(self.h)

    def backward(self, dlogits):
        dh = self.head2.backward(dlogits)
        dy = self.head1.backward(dh * (1.0 - self.h ** 2))
        dz_cls = self.ln_f.backward(dy)
        # only the class-token slot of z_L receives gradient from Eq. (4)
        dz = np.zeros((dz_cls.shape[0], self.embed.N + 1, dz_cls.shape[1]))
        dz[:, 0] = dz_cls
        for b in reversed(self.blocks):
            dz = b.backward(dz)
        return self.embed.backward(self.drop0.backward(dz))

    def params(self):
        out = {f"embed.{k}": v for k, v in self.embed.params().items()}
        for i, b in enumerate(self.blocks):
            out |= {f"block{i}.{k}": v for k, v in b.params().items()}
        out |= {f"ln_f.{k}": v for k, v in self.ln_f.params().items()}
        out |= {f"head1.{k}": v for k, v in self.head1.params().items()}
        out |= {f"head2.{k}": v for k, v in self.head2.params().items()}
        return out

    def grads(self):
        out = {f"embed.{k}": v for k, v in self.embed.grads().items()}
        for i, b in enumerate(self.blocks):
            out |= {f"block{i}.{k}": v for k, v in b.grads().items()}
        out |= {f"ln_f.{k}": v for k, v in self.ln_f.grads().items()}
        out |= {f"head1.{k}": v for k, v in self.head1.grads().items()}
        out |= {f"head2.{k}": v for k, v in self.head2.grads().items()}
        return out

    def n_params(self):
        return sum(p.size for p in self.params().values())


def softmax_cross_entropy(logits, labels):
    """Mean CE over the batch, and its gradient w.r.t. logits.

    labels: integer class indices (B,).
    """
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    p = e / e.sum(axis=1, keepdims=True)
    B = logits.shape[0]
    loss = -np.log(np.maximum(p[np.arange(B), labels], 1e-12)).mean()
    dlogits = p.copy()
    dlogits[np.arange(B), labels] -= 1.0
    return loss, dlogits / B
