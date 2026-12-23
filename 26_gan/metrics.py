"""
Evaluation for 26_gan: the paper's Parzen-window log-likelihood plus metrics the paper
does not have (nearest-neighbour distance to the training set, pairwise diversity,
class histogram from a classifier trained on real MNIST labels).
All distances are on raw [0,1] pixel vectors (784-d).
"""
import numpy as np
from pathlib import Path
from layers import Linear, ReLU, Sequential

SIGMAS = np.logspace(np.log10(0.05), np.log10(0.6), 20)
D_PIX = 784


def sqdist(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


def parzen_loglik(samples, x, sigmas, chunk=500):
    """Gaussian Parzen window centred on `samples`, bandwidth sigma, evaluated at each row
    of x. Returns (len(sigmas), len(x)) per-point log density in nats (784-d).
    log p(x) = logmeanexp_j( -|x-g_j|^2 / (2 s^2) ) - 784/2 * log(2 pi s^2)"""
    out = np.empty((len(sigmas), len(x)))
    logn = np.log(len(samples))
    for i in range(0, len(x), chunk):
        d2 = sqdist(x[i:i + chunk], samples).astype(np.float64)
        for si, s in enumerate(sigmas):
            z = -d2 / (2 * s * s)
            mx = z.max(1, keepdims=True)
            lse = (mx[:, 0] + np.log(np.exp(z - mx).sum(1)))
            out[si, i:i + chunk] = lse - logn - 0.5 * D_PIX * np.log(2 * np.pi * s * s)
    return out


def parzen_score(samples, val, test, sigmas=SIGMAS):
    """Paper protocol: pick sigma maximising mean validation log-lik, report mean test
    log-lik (and standard error over test points) at that sigma."""
    v = parzen_loglik(samples, val, sigmas).mean(1)
    best = int(v.argmax())
    t = parzen_loglik(samples, test, [sigmas[best]])[0]
    return dict(sigma=float(sigmas[best]), val_ll=float(v[best]), test_ll=float(t.mean()),
                test_se=float(t.std() / np.sqrt(len(t))), at_grid_edge=bool(best in (0, len(sigmas) - 1)))


def nn_dist(queries, ref, chunk=500):
    """L2 distance from each query to its nearest neighbour in ref, plus the index."""
    d, idx = np.empty(len(queries)), np.empty(len(queries), dtype=int)
    for i in range(0, len(queries), chunk):
        d2 = sqdist(queries[i:i + chunk], ref)
        idx[i:i + chunk] = d2.argmin(1)
        d[i:i + chunk] = np.sqrt(d2.min(1))
    return d, idx


def mean_pairwise(x):
    d2 = sqdist(x, x)
    n = len(x)
    return float(np.sqrt(d2).sum() / (n * (n - 1)))


def memorisation_stats(samples, train, test_ref):
    """NN distance of samples to train vs NN distance of held-out REAL images to train.
    A memorising model gives samples << real test images. frac_below_p1 = fraction of
    samples closer to a training image than 99% of real test images are."""
    ds, idx = nn_dist(samples, train)
    dt, _ = nn_dist(test_ref, train)
    p1 = np.percentile(dt, 1)
    return dict(nn_sample_mean=float(ds.mean()), nn_test_mean=float(dt.mean()),
                nn_ratio=float(ds.mean() / dt.mean()), frac_below_real_p1=float((ds < p1).mean())), ds, idx


# ---------------- classifier (own, numpy, real labels) -------------------------------

def build_classifier(rng):
    return Sequential([Linear(784, 256, rng), ReLU(), Linear(256, 256, rng), ReLU(),
                       Linear(256, 10, rng, std=0.05)])


def train_classifier(Xtr, ytr, Xte, yte, epochs=8, seed=0, lr=0.05, mom=0.9, bs=100):
    rng = np.random.default_rng(seed)
    net = build_classifier(rng)
    v = {n: np.zeros_like(p) for n, p, _, _ in net.params()}
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr) - bs + 1, bs):
            b = perm[i:i + bs]
            lg = net.forward(Xtr[b])
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            p[np.arange(bs), ytr[b]] -= 1.0
            net.backward(p / bs)
            for n, par, g, k in net.params():
                v[n] = mom * v[n] - lr * g[k]
                par += v[n]
    acc = float((net.forward(Xte).argmax(1) == yte).mean())
    return net, acc


def classify(net, x):
    lg = net.forward(x)
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p


def class_stats(net, x):
    p = classify(net, x)
    hist = np.bincount(p.argmax(1), minlength=10) / len(x)
    h = -(hist[hist > 0] * np.log(hist[hist > 0])).sum() / np.log(10)  # 1 = perfectly balanced
    return dict(class_entropy=float(h), max_prob=float(p.max(1).mean()),
                n_classes_hit=int((hist > 0.005).sum())), hist


def get_classifier(Xtr, ytr, Xte, yte, ckpt_dir):
    ckpt = Path(ckpt_dir) / "classifier.npz"
    ckpt.parent.mkdir(exist_ok=True)
    net = build_classifier(np.random.default_rng(0))
    if ckpt.exists():
        z = np.load(ckpt)
        for n, p, _, _ in net.params():
            p[...] = z[n]
        return net, float(z["acc"])
    net, acc = train_classifier(Xtr, ytr, Xte, yte)
    np.savez(ckpt, acc=acc, **{n: p for n, p, _, _ in net.params()})
    return net, acc
