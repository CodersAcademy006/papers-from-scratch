"""Post-hoc evaluation of a trained DCGAN generator on real MNIST (numpy only).
1. Train a small MLP classifier on REAL MNIST train, report real test accuracy.
2. Classify N generated digits: class histogram + entropy (mode coverage), mean confidence, share confident (>0.9),
   and distance to the nearest real train image (copying check). Same stats on real test images as the reference row.
3. Latent interpolation figure: linear paths between random z pairs, with the classifier's prediction under each frame.
usage: python eval_gen.py --params logs_kaggle/params_kaggle.npz --tag kaggle [--n 5000] [--smoke]
Caveat handled here: params npz holds no BN running stats, so G is run with batch statistics (train=True) on batches of 250,
the same mode the sample grids in train.py were NOT made in (they use running stats); this is the DCGAN-paper-style sampling."""
import argparse, json, time
from pathlib import Path
import numpy as np
from dcgan import build_G
from mnist_data import load_mnist
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--params", required=True); ap.add_argument("--tag", default="kaggle")
ap.add_argument("--n", type=int, default=5000); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--c", type=int, default=128); ap.add_argument("--d", type=int, default=64); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
H = Path(__file__).parent; t0 = time.time(); rng = np.random.default_rng(a.seed)
Xtr, ytr, Xte, yte = load_mnist()                       # real data, float64 in [0,1], flat 784
if a.smoke: Xtr, ytr, a.n, a.epochs = Xtr[:3000], ytr[:3000], 500, 1

# --- classifier: 784-256-10 MLP, ReLU, softmax CE, SGD momentum 0.9 (ponytail: fine for ~97-98%, not a SOTA classifier)
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 256)); b1 = np.zeros(256); W2 = rng.normal(0, np.sqrt(2 / 256), (256, 10)); b2 = np.zeros(10)
P = [W1, b1, W2, b2]; V = [np.zeros_like(p) for p in P]


def fwd(x):
    h = np.maximum(0, x @ P[0] + P[1]); z = h @ P[2] + P[3]; z = z - z.max(1, keepdims=True); e = np.exp(z); return h, e / e.sum(1, keepdims=True)


for ep in range(a.epochs):
    perm = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr) - 127, 128):
        ix = perm[i:i + 128]; x, y = Xtr[ix], ytr[ix]; h, p = fwd(x); d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
        g = [x.T @ ((d @ P[2].T) * (h > 0)), ((d @ P[2].T) * (h > 0)).sum(0), h.T @ d, d.sum(0)]
        for k in range(4): V[k] = 0.9 * V[k] - 0.05 * g[k]; P[k] += V[k]
    print(f"clf epoch {ep + 1} test acc {(fwd(Xte)[1].argmax(1) == yte).mean():.4f} t={time.time() - t0:.0f}s", flush=True)
clf_acc = float((fwd(Xte)[1].argmax(1) == yte).mean())

# --- generator
G = build_G(np.random.default_rng(0), 100, a.c); pz = np.load(H / a.params)
for n, p, _, _ in G.params(): p[...] = pz[f"G{n}"]


def gen(z, bs=250):
    out = [G.forward(z[i:i + bs].astype(np.float32), train=True) for i in range(0, len(z), bs)]
    return np.concatenate(out)[:, 0, 2:-2, 2:-2]       # crop the 2px pad back to 28x28, still in [-1,1]


def stats(x01, tag):
    p = fwd(x01.reshape(len(x01), -1))[1]; hist = np.bincount(p.argmax(1), minlength=10) / len(p)
    ent = float(-(hist[hist > 0] * np.log(hist[hist > 0])).sum()); conf = p.max(1)
    sub = Xtr[:10000]; d = (x01.reshape(len(x01), -1) ** 2).sum(1)[:, None] - 2 * x01.reshape(len(x01), -1) @ sub.T + (sub ** 2).sum(1)[None]
    nn = float(np.sqrt(np.maximum(d.min(1), 0)).mean())
    return dict(set=tag, n=len(x01), class_hist=[round(float(h), 4) for h in hist], class_entropy_nats=ent, max_entropy=float(np.log(10)),
                mean_confidence=float(conf.mean()), frac_conf_gt_0_9=float((conf > 0.9).mean()), mean_nn_dist_to_10k_real_train=nn)


z = rng.uniform(-1, 1, (a.n, 100)); x = gen(z); x01 = (x + 1) / 2
res = dict(classifier_test_acc=clf_acc, params=a.params, bn_mode="batch statistics, batch 250", generated=stats(x01, "generated"),
           real_test_reference=stats(Xte[:a.n], "real_test"), uniform_noise_reference=stats(rng.uniform(0, 1, (min(a.n, 1000), 28, 28)), "noise"))
(H / "logs_kaggle").mkdir(exist_ok=True); (H / "figures_kaggle").mkdir(exist_ok=True)
json.dump(res, open(H / "logs_kaggle" / f"eval_gen_{a.tag}{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items()}, indent=1))

# --- class histogram figure
fig, ax = plt.subplots(figsize=(6, 3.4)); w = 0.4
ax.bar(np.arange(10) - w / 2, res["generated"]["class_hist"], w, label="generated"); ax.bar(np.arange(10) + w / 2, res["real_test_reference"]["class_hist"], w, label="real test")
ax.set(xlabel="classifier prediction", ylabel="share", title=f"predicted class share (clf acc {clf_acc:.3f})"); ax.legend(); plt.tight_layout()
plt.savefig(H / "figures_kaggle" / f"class_hist_{a.tag}{'_smoke' if a.smoke else ''}.png", dpi=130); plt.close()

# --- latent interpolation: 8 paths x 10 frames, in one batch of 250 (rest random) so BN batch stats match the sampling mode above
R, C = 8, 10; z0 = rng.uniform(-1, 1, (R, 100)); z1 = rng.uniform(-1, 1, (R, 100)); t = np.linspace(0, 1, C)[None, :, None]
zi = ((1 - t) * z0[:, None] + t * z1[:, None]).reshape(R * C, 100); zb = np.concatenate([zi, rng.uniform(-1, 1, (250 - R * C, 100))])
xi = (gen(zb)[:R * C] + 1) / 2; pred = fwd(xi.reshape(len(xi), -1))[1].argmax(1).reshape(R, C)
fig, ax = plt.subplots(R, C, figsize=(C * 0.9, R * 1.0))
for r in range(R):
    for c in range(C):
        ax[r, c].imshow(xi[r * C + c], cmap="gray", vmin=0, vmax=1); ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].set_xlabel(str(pred[r, c]), fontsize=7, labelpad=1)
plt.suptitle("latent interpolation (digit = classifier prediction)", fontsize=9); plt.tight_layout()
plt.savefig(H / "figures_kaggle" / f"interpolation_{a.tag}{'_smoke' if a.smoke else ''}.png", dpi=130)
print(f"total {time.time() - t0:.0f}s")
