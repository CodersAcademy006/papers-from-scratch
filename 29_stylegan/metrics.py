"""Evaluation: a small numpy MLP classifier on real 16x16 MNIST gives (a) features for a Frechet distance (stand-in for FID,
which needs Inception; absolute numbers are NOT comparable to published FID), (b) class prediction for class coverage and for the
style-mixing 'who owns the digit' test, (c) feature space for perceptual path length (PPL). All numpy."""
import numpy as np
from stylegan import pixelnorm


class Clf:
    def __init__(s, rng, h=64):
        s.W1 = (rng.standard_normal((256, h)) * np.sqrt(2 / 256)).astype(np.float32); s.b1 = np.zeros(h, np.float32)
        s.W2 = (rng.standard_normal((h, 10)) * np.sqrt(1 / h)).astype(np.float32); s.b2 = np.zeros(10, np.float32)

    def feat(s, x): return np.maximum(x.reshape(len(x), -1) @ s.W1 + s.b1, 0)
    def logits(s, x): return s.feat(x) @ s.W2 + s.b2
    def predict(s, x): return s.logits(x).argmax(1)

    def fit(s, X, y, rng, epochs=6, bs=100, lr=2e-3):
        P = [s.W1, s.b1, s.W2, s.b2]; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for i in range(0, len(X) - bs + 1, bs):
                xb = X[perm[i:i + bs]].reshape(bs, -1); yb = y[perm[i:i + bs]]
                h = np.maximum(xb @ s.W1 + s.b1, 0); lo = h @ s.W2 + s.b2; pr = np.exp(lo - lo.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
                d = pr; d[np.arange(bs), yb] -= 1; d /= bs; dh = (d @ s.W2.T) * (h > 0)
                G = [xb.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]; t += 1
                for j, (p, g) in enumerate(zip(P, G)):
                    m[j] = .9 * m[j] + .1 * g; v[j] = .999 * v[j] + .001 * g * g
                    p -= lr * (m[j] / (1 - .9 ** t)) / (np.sqrt(v[j] / (1 - .999 ** t)) + 1e-8)


def frechet(f1, f2):
    """||mu1-mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^(1/2)); trace of the sqrt from eigenvalues of S1 S2 (real parts of sqrt)."""
    f1, f2 = f1.astype(np.float64), f2.astype(np.float64); m1, m2 = f1.mean(0), f2.mean(0)
    S1, S2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    ev = np.linalg.eigvals(S1 @ S2); tr = np.sqrt(np.maximum(ev.real, 0)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(S1) + np.trace(S2) - 2 * tr)


def gen_batches(G, n, rng, bs=250, psi=1.0, w_avg=None):
    out = []
    for i in range(0, n, bs):
        z = rng.standard_normal((min(bs, n - i), G.zdim)).astype(np.float32); w = G.to_w(z)
        if psi != 1.0: w = w_avg + psi * (w - w_avg)
        out.append(G.synth([w] * G.L))
    return np.concatenate(out)


def class_stats(clf, X):
    lo = clf.logits(X); pr = np.exp(lo - lo.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    hist = np.bincount(pr.argmax(1), minlength=10) / len(X); ent = -(hist[hist > 0] * np.log(hist[hist > 0])).sum()
    return float(ent), float(pr.max(1).mean()), hist


def ppl(G, clf, rng, n=300, eps=1e-2):
    """Paper's perceptual path length with the classifier feature space instead of VGG: interpolate in W (or pixel-normed z when
    there is no mapping net), same noise at both ends, mean of ||f(a)-f(b)||^2 / eps^2 after dropping the top/bottom 1%."""
    z0 = rng.standard_normal((n, G.zdim)).astype(np.float32); z1 = rng.standard_normal((n, G.zdim)).astype(np.float32)
    w0, w1 = (G.to_w(z0), G.to_w(z1)); t = rng.uniform(size=(n, 1)).astype(np.float32)
    noise = [rng.standard_normal((n, 1, hw, hw)).astype(np.float32) for hw in (4, 4, 8, 8, 16, 16)]
    a = G.synth([w0 + t * (w1 - w0)] * G.L, noise); b = G.synth([w0 + (t + eps) * (w1 - w0)] * G.L, noise)
    d = ((clf.feat(a) - clf.feat(b)) ** 2).sum(1) / eps ** 2; lo, hi = np.percentile(d, [1, 99])
    return float(d[(d >= lo) & (d <= hi)].mean())


def mixing_ownership(G, clf, rng, n=600):
    """Style mixing quantified: take source A's styles everywhere except layers in a group, which come from B. Report how often the
    predicted digit class equals A's / B's. groups: coarse = layers 0-1 (4x4), middle = 2-3 (8x8), fine = 4-5 (16x16). Same noise."""
    zA = rng.standard_normal((n, G.zdim)).astype(np.float32); zB = rng.standard_normal((n, G.zdim)).astype(np.float32)
    wA, wB = G.to_w(zA), G.to_w(zB); noise = [rng.standard_normal((n, 1, hw, hw)).astype(np.float32) for hw in (4, 4, 8, 8, 16, 16)]
    cA, cB = clf.predict(G.synth([wA] * G.L, noise)), clf.predict(G.synth([wB] * G.L, noise)); keep = cA != cB; out = {}
    for name, lay in (("coarse", (0, 1)), ("middle", (2, 3)), ("fine", (4, 5))):
        c = clf.predict(G.synth([wB if k in lay else wA for k in range(G.L)], noise))
        out[name] = dict(same_as_A=float((c == cA)[keep].mean()), same_as_B=float((c == cB)[keep].mean()))
    return out


def noise_effect(G, rng, n=100, draws=8):
    """Per-pixel std over noise draws at fixed w, averaged over images (paper Fig 5: noise only changes stochastic detail)."""
    z = rng.standard_normal((n, G.zdim)).astype(np.float32); w = G.to_w(z)
    ims = np.stack([G.synth([w] * G.L) for _ in range(draws)])           # fresh noise each call
    return float(ims.std(0).mean()), float(ims.mean(0).std())
