"""
The optimizer ViT is trained with, assembled from Section 4.1, Table 3 and
Appendix B.1 of arXiv:2010.11929.

Section 4.1: "We train all models, including ResNets, using Adam with
beta_1 = 0.9, beta_2 = 0.999, a batch size of 4096 and apply a high weight
decay of 0.1 ... We use a linear learning rate warmup and decay".

Table 3, row ViT-* on ImageNet (the from-scratch row, the relevant one
here since this folder has no pre-training dataset): 300 epochs, base LR
3e-3, cosine decay, weight decay 0.3, dropout 0.1, and in the caption,
"All models are trained with a batch size of 4096 and learning rate warmup
of 10k steps. For ImageNet we found it beneficial to additionally apply
gradient clipping at global norm 1."

Adam itself is 04_adam/adam.py's algorithm (Kingma & Ba, arXiv:1412.6980,
Algorithm 1) with bias correction, re-implemented here over a parameter
dict rather than a flat vector.

Weight-decay placement is an ambiguity the paper does not resolve in text:
"apply a high weight decay" could mean an L2 term added to the gradient
(classic Adam+L2) or the decoupled AdamW update. 2020 Google Flax training
code generally used the decoupled form, but the paper says Adam and cites
Kingma & Ba, not Loshchilov & Hutter. Both are implemented, selectable by
`decoupled`, with the literal reading (L2 into the gradient, decoupled=
False) as the default, and the difference is measured rather than assumed
-- see JOURNAL.md.
"""
import numpy as np


def global_norm(grads):
    return np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))


def clip_by_global_norm(grads, max_norm):
    """Table 3's 'gradient clipping at global norm 1'. Returns the norm
    before clipping so training can log it."""
    gn = global_norm(grads)
    if max_norm is not None and gn > max_norm:
        scale = max_norm / (gn + 1e-6)
        for k in grads:
            grads[k] = grads[k] * scale
    return gn


def lr_schedule(step, base_lr, warmup_steps, total_steps):
    """Linear warmup then cosine decay to zero (Table 3: 'LR decay = cosine'
    for the from-scratch ViT-* row, with warmup)."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    t = min(max(t, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + np.cos(np.pi * t))


class Adam:
    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.0, decoupled=False, no_decay_keys=()):
        self.lr = lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.wd = weight_decay
        self.decoupled = decoupled
        # Parameters whose name ends with any of these are excluded from
        # weight decay. Empty by default: the paper gives no exclusion list,
        # so the literal reading decays everything.
        self.no_decay_keys = tuple(no_decay_keys)
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def _decays(self, k):
        return self.wd > 0 and not (self.no_decay_keys and k.endswith(self.no_decay_keys))

    def step(self, params, grads, lr=None):
        """In-place update of every array in `params`."""
        self.t += 1
        lr = self.lr if lr is None else lr
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t

        for k, p in params.items():
            g = grads[k]
            if self._decays(k) and not self.decoupled:
                g = g + self.wd * p                     # classic Adam + L2
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if self._decays(k) and self.decoupled:
                p -= lr * self.wd * p                   # AdamW-style
