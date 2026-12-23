"""
How much should the Parzen number be trusted? Score several fixed 'generators' that need no
training, with the same protocol as the paper (n=2000 samples, sigma by validation CV, 2000 test
points), on real MNIST. If a trivial/degenerate sample set beats or matches a good one, the metric
is not measuring sample quality. Saves figures/parzen_baselines.png, logs/parzen_baselines.json.
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import metrics
from mnist_data import load_mnist

N = 2000
Xall, yall, Xte, _ = load_mnist()
Xall, Xte = Xall.astype(np.float32), Xte.astype(np.float32)
X, Xval = Xall[:50000], Xall[50000:]
rng = np.random.default_rng(0)
val, test = Xval[:N], Xte[:N]
img = lambda a: a.reshape(-1, 28, 28)
sets = {
    "real train images (a memoriser)": X[:N],
    "real train, shifted 3px": np.roll(img(X[:N]), 3, axis=2).reshape(N, 784),
    "real train, blurred (3x3 mean)": sum(np.roll(np.roll(img(X[:N]), a, 1), b, 2) for a in (-1, 0, 1) for b in (-1, 0, 1)).reshape(N, 784) / 9,
    "mean image + gaussian noise": np.clip(X.mean(0) + rng.normal(0, 0.3, (N, 784)), 0, 1).astype(np.float32),
    "pixel-shuffled real (same pixel stats, no structure)": np.stack([rng.permutation(r) for r in X[:N]]),
    "uniform noise": rng.random((N, 784)).astype(np.float32),
}
out = {}
for name, S in sets.items():
    r = metrics.parzen_score(S, val, test)
    out[name] = r
    print(f"{name:55s} test ll {r['test_ll']:9.1f} +- {r['test_se']:.1f}  sigma {r['sigma']:.3f}", flush=True)
json.dump(out, open("logs/parzen_baselines.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(9, 3.2))
names = list(out)
ax.barh(range(len(names)), [out[n]["test_ll"] for n in names], xerr=[out[n]["test_se"] for n in names], color="#4c78a8")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Parzen test log-likelihood (nats), n=2000 samples"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Parzen score of sample sets that are not generative models")
fig.tight_layout(); fig.savefig("figures/parzen_baselines.png", dpi=140)
