"""Evaluation helpers, numpy. MNIST has no Inception features, so quality is measured with a Frechet distance in the feature space of a small
MNIST classifier (784-256-32-10 MLP, trained here on real MNIST train). This is an FID-style number, NOT comparable with published FIDs.
Also: FLOP counting from the real tensor shapes seen in a forward pass."""
import numpy as np


class MLP:
    def __init__(s, seed=0):
        r = np.random.default_rng(seed); sz = [784, 256, 32, 10]
        s.W = [r.standard_normal((a, b)).astype(np.float32) * np.sqrt(2 / a) for a, b in zip(sz[:-1], sz[1:])]; s.b = [np.zeros(b, np.float32) for b in sz[1:]]

    def feats(s, x):
        h1 = np.maximum(x @ s.W[0] + s.b[0], 0); return h1, np.maximum(h1 @ s.W[1] + s.b[1], 0)

    def logits(s, x): return s.feats(x)[1] @ s.W[2] + s.b[2]

    def fit(s, X, y, epochs=5, bs=128, lr=1e-3, seed=0):
        r = np.random.default_rng(seed); P = s.W + s.b; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
        for _ in range(epochs):
            perm = r.permutation(len(X))
            for i in range(0, len(X) - bs + 1, bs):
                idx = perm[i:i + bs]; x = X[idx]; h1, h2 = s.feats(x); z = h2 @ s.W[2] + s.b[2]
                p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); dz = p; dz[np.arange(bs), y[idx]] -= 1; dz /= bs
                dh2 = (dz @ s.W[2].T) * (h2 > 0); dh1 = (dh2 @ s.W[1].T) * (h1 > 0)
                G = [x.T @ dh1, h1.T @ dh2, h2.T @ dz, dh1.sum(0), dh2.sum(0), dz.sum(0)]; t += 1
                for j, (p_, g) in enumerate(zip(P, G)):
                    m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g ** 2; p_ -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        return s

    def acc(s, X, y): return float((s.logits(X).argmax(1) == y).mean())


def frechet(f1, f2):
    """Frechet distance between Gaussians fitted to two feature sets. tr sqrt(C1 C2) = sum sqrt(eig(C1 C2)) (eigenvalues real, >= 0 up to noise)."""
    f1, f2 = f1.astype(np.float64), f2.astype(np.float64); m1, m2 = f1.mean(0), f2.mean(0); C1, C2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    ev = np.linalg.eigvals(C1 @ C2); tr = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(C1) + np.trace(C2) - 2 * tr)


def to_mnist28(x32):
    """(N,1,32,32) in [-1,1] -> (N,784) in [0,1], centre crop (data was padded by 2 with -1)."""
    return ((np.clip(x32[:, 0, 2:30, 2:30], -1, 1) + 1) / 2).reshape(len(x32), 784).astype(np.float32)


def sample_stats(clf, x784):
    """Quality numbers of a sample set: mean max-softmax confidence, class-histogram entropy (max log 10 = 2.303), 32-d features."""
    z = clf.logits(x784); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    h = np.bincount(z.argmax(1), minlength=10) / len(z); ent = float(-(h[h > 0] * np.log(h[h > 0])).sum())
    return dict(conf=float(p.max(1).mean()), class_entropy=ent), clf.feats(x784)[1]


def forward_macs(net):
    """Multiply-accumulates of the LAST forward pass of a UNet (Conv + Linear, read from cached shapes), per whole batch. FLOPs ~ 2*MACs; ignores norms/activations."""
    from layers import Conv, Linear
    tot = 0
    for l in net.leaves():
        if isinstance(l, Conv): c2 = l.c[0]; tot += c2.shape[0] * c2.shape[1] * l.p["W"].shape[0]
        elif isinstance(l, Linear): tot += l.x.shape[0] * l.p["W"].shape[0] * l.p["W"].shape[1]
    return tot
