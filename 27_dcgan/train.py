"""Train DCGAN on real MNIST (28x28 zero-padded to 32x32, scaled to [-1,1] as in the paper's tanh range). Saves per-epoch sample grids, curves, params.
usage: python train.py [--smoke] --epochs N --deadline MIN --c 128 --d 64 --bs 128 --wandb --tag name"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from dcgan import build_G, build_D, d_loss_and_grads, g_loss_and_grads, Adam
from mnist_data import load_mnist

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--deadline", type=float, default=100)
ap.add_argument("--c", type=int, default=128); ap.add_argument("--d", type=int, default=64); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--b1", type=float, default=0.5); ap.add_argument("--tag", default="main")
ap.add_argument("--wandb", action="store_true"); ap.add_argument("--out", default="."); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); t0 = time.time(); out = Path(a.out); (out / "logs").mkdir(exist_ok=True); (out / "figures").mkdir(exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def grid(x, n=8):
    x = (np.asarray(x)[: n * n, 0] + 1) / 2; return np.concatenate([np.concatenate(list(x[r * n:(r + 1) * n]), 1) for r in range(n)], 0)


X = load_mnist()[0][: 2000 if a.smoke else 60000].reshape(-1, 28, 28).astype(np.float32)
if X.max() > 1.5: X = X / 255.0
X = np.pad(X * 2 - 1, ((0, 0), (2, 2), (2, 2)), constant_values=-1)[:, None]
rng = np.random.default_rng(a.seed); G = build_G(rng, 100, a.c); D = build_D(rng, a.d)
oG, oD = Adam(G, a.lr, a.b1), Adam(D, a.lr, a.b1)
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="27_dcgan", name=f"dcgan-{a.tag}" + ("-smoke" if a.smoke else ""),
                                   config=dict(vars(a), g_params=sum(p.size for _, p, _, _ in G.params()), d_params=sum(p.size for _, p, _, _ in D.params())))
zfix = np.random.default_rng(123).uniform(-1, 1, (64, 100)).astype(np.float32); hist = []; step = 0
for ep in range(1, a.epochs + 1):
    te = time.time(); perm = rng.permutation(len(X)); acc = np.zeros(5); nb = 0
    for i in range(0, len(X) - a.bs + 1, a.bs):
        xr = X[perm[i:i + a.bs]]; z = rng.uniform(-1, 1, (a.bs, 100)).astype(np.float32)
        xf = G.forward(z); Ld, Dr, Df = d_loss_and_grads(D, xr, xf); oD.step()
        Lg = g_loss_and_grads(G, D, z); oG.step()  # D grads from this pass are discarded: oD.step() is not called
        gn = float(np.sqrt(sum((g[k] ** 2).sum() for _, _, g, k in G.params())))
        acc += [Ld, Lg, Dr, Df, gn]; nb += 1; step += 1
        if run and step % 20 == 0:
            run.log(dict(d_loss=Ld, g_loss=Lg, d_real=Dr, d_fake=Df, g_grad_norm=gn, img_per_s=a.bs / max(1e-9, time.time() - te) * nb, fake_mean=float(xf.mean()), fake_std=float(xf.std())), step=step)
        if (time.time() - t0) / 60 > a.deadline: break
    acc /= max(nb, 1); S = G.forward(zfix, train=False); row = dict(epoch=ep, d_loss=acc[0], g_loss=acc[1], d_real=acc[2], d_fake=acc[3], g_grad_norm=acc[4], secs=time.time() - te,
                                                                    sample_mean=float(S.mean()), sample_std=float(S.std()), sample_unique=int(len({s.round(1).tobytes() for s in S[:, 0, ::4, ::4]})))
    hist.append(row); print(json.dumps(row), flush=True)
    plt.imsave(out / "figures" / f"samples_{a.tag}_ep{ep:03d}.png", grid(S), cmap="gray")
    if run: run.log(dict(epoch=ep, **{f"ep_{k}": v for k, v in row.items() if k != "epoch"}, samples=wandb.Image(grid(S))), step=step)
    json.dump(hist, open(out / "logs" / f"train_{a.tag}.json", "w"), indent=1)
    if (time.time() - t0) / 60 > a.deadline: print("deadline hit, stopping", flush=True); break
pg = {f"G{n}": p for n, p, _, _ in G.params()}; pd = {f"D{n}": p for n, p, _, _ in D.params()}
np.savez(out / "logs" / f"params_{a.tag}.npz", **pg, **pd)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6)); e = [h["epoch"] for h in hist]
ax[0].plot(e, [h["d_loss"] for h in hist], label="D loss"); ax[0].plot(e, [h["g_loss"] for h in hist], label="G loss (non-sat)"); ax[0].legend(); ax[0].set_title("losses")
ax[1].plot(e, [h["d_real"] for h in hist], label="D(x)"); ax[1].plot(e, [h["d_fake"] for h in hist], label="D(G(z))"); ax[1].legend(); ax[1].set_title("discriminator outputs")
ax[2].plot(e, [h["g_grad_norm"] for h in hist]); ax[2].set_title("G grad norm"); ax[2].set_yscale("log")
for x in ax: x.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(out / "figures" / f"training_curves_{a.tag}.png", dpi=130)
if run: run.finish()
