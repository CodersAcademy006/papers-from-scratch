"""Issue #133. Frechet distance in the hidden features of a small MNIST classifier, over n samples per (sampler, S) cell.
usage: python eval_gpu.py --params P.npz [--smoke] --deadline MIN"""
import argparse, json, time
import numpy as np
from scipy.linalg import sqrtm
from ddim import load_net, sample
from mnist_data import load_mnist

ap = argparse.ArgumentParser(); ap.add_argument("--params", required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--deadline", type=float, default=150); ap.add_argument("--wandb", action="store_true")
a = ap.parse_args(); T0 = time.time()
n, bs, Ss = (64, 32, [10, 20]) if a.smoke else (2000, 250, [10, 20, 50, 100, 1000])
tag = "smoke" if a.smoke else "full"
Xtr, ytr, Xte, yte = load_mnist(); Xtr, Xte = Xtr.astype(np.float32), Xte.astype(np.float32)
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.standard_normal((784, 256)).astype(np.float32) * 0.05, np.zeros(256, np.float32), rng.standard_normal((256, 10)).astype(np.float32) * 0.05, np.zeros(10, np.float32)


def fwd(x):
    h = np.maximum(x @ W1 + b1, 0); z = h @ W2 + b2; z -= z.max(1, keepdims=True); p = np.exp(z)
    return h, p / p.sum(1, keepdims=True)


vel = [np.zeros_like(q) for q in (W1, b1, W2, b2)]
for ep in range(1 if a.smoke else 5):
    perm = rng.permutation(60000)
    for i in range(0, 60000, 128):
        j = perm[i:i + 128]; x = Xtr[j]; h, p = fwd(x); p[np.arange(len(j)), ytr[j]] -= 1; p /= len(j)
        dh = (p @ W2.T) * (h > 0)
        for k, (q, g) in enumerate(zip((W1, b1, W2, b2), (x.T @ dh, dh.sum(0), h.T @ p, p.sum(0)))): vel[k] = 0.9 * vel[k] - 0.05 * g; q += vel[k]
acc = float((fwd(Xte)[1].argmax(1) == yte).mean()); print("classifier test acc", acc, flush=True)


def stats(x):
    h = fwd(x)[0].astype(np.float64); return h.mean(0), np.cov(h, rowvar=False)


mu_r, C_r = stats(Xte)


def measure(x01):
    mu, C = stats(x01); cov = sqrtm(C @ C_r); p = fwd(x01)[1]; share = np.bincount(p.argmax(1), minlength=10) / len(p)
    return dict(fd=float(((mu - mu_r) ** 2).sum() + np.trace(C + C_r - 2 * cov.real)), min_class_share=float(share.min()), max_class_share=float(share.max()),
                conf=float(p.max(1).mean()), entropy=float(-(p * np.log(p + 1e-12)).sum(1).mean()), pix_mean=float(x01.mean()), pix_std=float(x01.std()))


R = dict(n=n, classifier_test_acc=acc, real_train=measure(Xtr[rng.permutation(60000)[:n]]), noise=measure(np.clip(rng.standard_normal((n, 784)) * 0.5 + 0.5, 0, 1).astype(np.float32)), cells=[])
save = lambda: json.dump(R, open(f"logs/eval_{tag}.json", "w"), indent=1)
net = load_net(a.params); xT = np.random.default_rng(1).standard_normal((n, 1, 32, 32)).astype(np.float32)
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", group="31_ddim", name=f"eval-{tag}", config=vars(a))
    run.log(dict(classifier_test_acc=acc, real_fd=R["real_train"]["fd"], noise_fd=R["noise"]["fd"]))
ETAS = {"eta0": 0.0, "eta1": 1.0, "hat": "hat"}
cells = [("hat", Ss[-1])] + [(k, S) for S in Ss for k in ETAS if (k, S) != ("hat", Ss[-1])]  # the cell both verdicts need goes first
for name, S in cells:
    eta = ETAS[name]
    if (time.time() - T0) / 60 > a.deadline: print("deadline, stopping", flush=True); break
    t = time.time(); g = np.random.default_rng(1000 + S)
    out = np.concatenate([sample(net, xT[i:i + bs], S, eta, g) for i in range(0, n, bs)])
    x01 = ((out[:, 0, 2:30, 2:30] + 1) / 2).reshape(n, -1).astype(np.float32)
    c = dict(sampler=name, S=S, secs=time.time() - t, **measure(x01)); R["cells"].append(c); save(); print(json.dumps(c), flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.imsave(f"figures/{tag}_{name}_S{S}.png", np.concatenate([np.concatenate(list(x01[r * 8:r * 8 + 8].reshape(8, 28, 28)), 1) for r in range(8)], 0), cmap="gray")
    if run: run.log({**{k: v for k, v in c.items() if k != "sampler"}, f"fd_{name}": c["fd"]})
get = lambda s, S: next((c for c in R["cells"] if c["sampler"] == s and c["S"] == S), None)
full = get("hat", 1000)
R["pass30"] = None if full is None else bool(full["fd"] <= 0.05 * R["noise"]["fd"] and full["min_class_share"] >= 0.05)
low = [(get("eta0", S), get("eta1", S), get("hat", S)) for S in (10, 20)]
R["pass31"] = None if not R["pass30"] or any(c is None for t in low for c in t) else bool(all(z["fd"] <= 0.9 * o["fd"] and z["fd"] <= 0.9 * h["fd"] for z, o, h in low))
R["total_min"] = (time.time() - T0) / 60; save(); print("PASS30", R["pass30"], "PASS31", R["pass31"], flush=True)
if run: run.finish()
