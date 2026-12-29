"""Train DDPM on real MNIST (28x28 zero-padded to 32x32, [-1,1]). L_simple, linear beta 1e-4..0.02, T=1000, Adam lr 2e-4, EMA. Saves curves, sample grids from the EMA model, forward-process figure.
usage: python train.py [--smoke] --steps N --deadline MIN --ch 32 --bs 64 --wandb --tag name"""
import time, json, argparse
from pathlib import Path
import numpy as np
from unet import UNet
from xp import np as xp, host
from ddpm import schedule, loss_and_grads, sample
from mnist_data import load_mnist

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--deadline", type=float, default=100)
ap.add_argument("--ch", type=int, default=32); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--tag", default="main"); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n_sample", type=int, default=16)
ap.add_argument("--save_every", type=int, default=5000); ap.add_argument("--sample_T", type=int, default=1000)
a = ap.parse_args(); t0 = time.time()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Path("logs").mkdir(exist_ok=True); Path("figures").mkdir(exist_ok=True)


def grid(x, n=4):
    x = (np.clip(np.asarray(x)[:, 0], -1, 1) + 1) / 2; return np.concatenate([np.concatenate(list(x[r * n:(r + 1) * n]), 1) for r in range(len(x) // n)], 0)


X = load_mnist()[0][: 512 if a.smoke else 60000].reshape(-1, 28, 28).astype(np.float32)
if X.max() > 1.5: X = X / 255.0
X = np.pad(X * 2 - 1, ((0, 0), (2, 2), (2, 2)), constant_values=-1)[:, None]
rng = np.random.default_rng(a.seed); net = UNet(rng, ch=a.ch); _, _, abar = schedule(); T = 1000
ema = [p.copy() for _, p, _, _ in net.params()]; m = [xp.zeros_like(p) for _, p, _, _ in net.params()]; v = [xp.zeros_like(p) for _, p, _, _ in net.params()]
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", group="30_ddpm", name=f"ddpm-{a.tag}" + ("-smoke" if a.smoke else ""),
                                   config=dict(vars(a), params=sum(p.size for _, p, _, _ in net.params())))
# forward process figure (Fig. 3 idea): one digit noised at several t
x0 = X[:1]; ts = [0, 50, 150, 300, 600, 999]; e = rng.standard_normal(x0.shape).astype(np.float32)
row = [np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * e for t in ts]
fig, ax = plt.subplots(1, len(ts), figsize=(2 * len(ts), 2.2))
for i, t in enumerate(ts): ax[i].imshow(np.clip(row[i][0, 0], -1, 1), cmap="gray", vmin=-1, vmax=1); ax[i].set_title(f"t={t}"); ax[i].axis("off")
plt.tight_layout(); plt.savefig(f"figures/forward_process_{a.tag}.png", dpi=120); plt.close()
hist = []; Lacc, na = 0.0, 0; te = time.time()
for step in range(1, a.steps + 1):
    idx = rng.integers(0, len(X), a.bs); x0 = X[idx]; t = rng.integers(0, T, a.bs); eps = rng.standard_normal(x0.shape).astype(np.float32)
    L = loss_and_grads(net, x0, t, eps, abar); gn = 0.0
    for i, (_, p, g, k) in enumerate(net.params()):
        gr = g[k]; gn += (gr ** 2).sum(); m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr ** 2
        p -= a.lr * (m[i] / (1 - 0.9 ** step)) / ((v[i] / (1 - 0.999 ** step)) ** 0.5 + 1e-8); ema[i] = a.ema * ema[i] + (1 - a.ema) * p
    Lacc += L; na += 1
    if step % 50 == 0 or step == a.steps:
        row = dict(step=step, loss=Lacc / na, grad_norm=float(gn) ** 0.5, secs=time.time() - te, steps_per_s=na / (time.time() - te)); hist.append(row); print(json.dumps(row), flush=True)
        if run:
            ex = {}; xe = X[:16]; ee = np.random.default_rng(7).standard_normal(xe.shape).astype(np.float32)
            for b in range(4): ex[f"loss_t{b * 250}_{b * 250 + 250}"] = loss_and_grads(net, xe, np.full(16, b * 250 + 125), ee, abar)  # fixed batch/noise per time bucket
            wn = float(sum((p ** 2).sum() for _, p, _, _ in net.params())) ** 0.5; en = float(sum((q ** 2).sum() for q in ema)) ** 0.5
            run.log(dict(loss=row["loss"], grad_norm=row["grad_norm"], steps_per_s=row["steps_per_s"], lr=a.lr, ema_decay=a.ema, last_batch_loss=float(L), wnorm=wn, ema_wnorm=en,
                         ema_gap=float(sum(((p - q) ** 2).sum() for (_, p, _, _), q in zip(net.params(), ema))) ** 0.5,
                         gpu_mem_gb=xp.get_default_memory_pool().total_bytes() / 1e9 if xp.__name__ == "cupy" else 0.0, elapsed_min=(time.time() - t0) / 60, **ex), step=step)
        Lacc, na, te = 0.0, 0, time.time(); json.dump(hist, open(f"logs/train_{a.tag}.json", "w"), indent=1)
    if step % a.save_every == 0: np.savez(f"logs/params_{a.tag}.npz", **{n: host(e_) for (n, _, _, _), e_ in zip(net.params(), ema)})  # EMA checkpoint
    if (time.time() - t0) / 60 > a.deadline: print("deadline hit, stopping", flush=True); break
# sample with the EMA weights
live = [p.copy() for _, p, _, _ in net.params()]
for (_, p, _, _), e_ in zip(net.params(), ema): p[...] = e_
S = sample(net, a.n_sample, (1, 32, 32), np.random.default_rng(1), T=a.sample_T); plt.imsave(f"figures/samples_ema_{a.tag}.png", grid(S), cmap="gray")
np.savez(f"logs/params_{a.tag}.npz", **{n: host(p) for n, p, _, _ in net.params()})
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot([h["step"] for h in hist], [h["loss"] for h in hist]); ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("L_simple")
ax.set_title("DDPM training loss (MNIST)"); plt.tight_layout(); plt.savefig(f"figures/training_loss_{a.tag}.png", dpi=130)
if run: run.log(dict(samples=wandb.Image(grid(S))), step=a.steps); run.finish()
