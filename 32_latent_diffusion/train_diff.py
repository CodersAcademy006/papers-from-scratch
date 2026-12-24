"""Stage 2: DDPM on pixels (--space pixel) or on autoencoder latents (--space latent), same U-Net, same T, same optimiser, same steps.
Every --eval_every steps: sample --n_eval images with EMA weights (latent: decode with the AE), score them with the MNIST-classifier Frechet distance.
usage: python train_diff.py --space pixel|latent [--ae_tag main] --steps N --deadline MIN --tag name [--smoke] [--wandb]"""
import time, json, argparse
from pathlib import Path
import numpy as np
from unet import UNet
from ddpm import schedule, loss_and_grads, sample, Adam
from autoencoder import AE
from evalnet import MLP, frechet, to_mnist28, sample_stats, forward_macs
from common import load_data, grid, wb

ap = argparse.ArgumentParser()
ap.add_argument("--space", choices=["pixel", "latent"], required=True); ap.add_argument("--ae_tag", default="main"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--deadline", type=float, default=60); ap.add_argument("--ch", type=int, default=32); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ema", type=float, default=0.995); ap.add_argument("--T", type=int, default=250)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--n_eval", type=int, default=128); ap.add_argument("--n_final", type=int, default=256)
ap.add_argument("--tag", default=None); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); a.tag = a.tag or a.space; t0 = time.time()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Path("logs").mkdir(exist_ok=True); Path("figures").mkdir(exist_ok=True)
Xtr, ytr, Xte, yte = load_data(512 if a.smoke else None)
# fixed evaluation classifier (trained on real MNIST train, 28x28 in [0,1]); reference features from the real TEST set
X784, Xte784 = to_mnist28(Xtr if not a.smoke else load_data()[0]), to_mnist28(Xte)
yfull = ytr if not a.smoke else load_data()[1]
clf = MLP(0).fit(X784, yfull, epochs=1 if a.smoke else 5); ref_stats, ref_f = sample_stats(clf, Xte784[:2000])
# floor: Frechet distance of REAL images (disjoint test slice, n = n_final) to the reference; no generator can beat it at this n
ref_stats['fd_real_floor'] = frechet(sample_stats(clf, Xte784[2000:2000 + a.n_final])[1], ref_f); ref_stats['clf_test_acc'] = clf.acc(Xte784, yte)
rng = np.random.default_rng(a.seed)
# diffusion schedule: T=250 with betas scaled x4 so abar_T is about the same as T=1000 linear 1e-4..0.02 (deviation, see JOURNAL)
f = 1000 / a.T; sched = schedule(a.T, 1e-4 * f, 0.02 * f); abar = sched[2]
if a.space == "pixel": D = Xtr; shape = (1, 32, 32); in_ch = 1; ae = None; scale = 1.0
else:
    L = np.load(f"logs/latents_{a.ae_tag}.npz"); scale = float(L["scale"]); D = (L["z"] * scale).astype(np.float32)
    if a.smoke: D = D[:512]
    shape = D.shape[1:]; in_ch = shape[0]; w = np.load(f"logs/ae_{a.ae_tag}.npz"); ae = AE(np.random.default_rng(0), zc=in_ch)
    for n, p, _, _ in ae.params(): p[...] = w[n]
net = UNet(rng, ch=a.ch, in_ch=in_ch); opt = Adam(net.params(), a.lr, ema=a.ema); nparam = sum(p.size for _, p, _, _ in net.params())
run = wb(a, "", f"{a.space}-{a.tag}" + ("-smoke" if a.smoke else ""), dict(vars(a), params=nparam, data_shape=list(D.shape[1:])))
wandb = __import__("wandb") if run else None
# measured cost of one forward on a bs-sized batch, and of the AE decoder for n samples
net.forward(D[:a.bs], np.zeros(a.bs, np.float32)); macs_fwd = forward_macs(net) / a.bs
dec_macs = 0
if ae is not None:
    from layers import Conv
    ae.decode(D[:4] / scale); dec_macs = sum(l.c[0].shape[0] * l.c[0].shape[1] * l.p["W"].shape[0] for l in ae.dec.layers if isinstance(l, Conv)) / 4
print(f"{a.space}: data {D.shape[1:]}, unet params {nparam}, fwd MACs/sample {macs_fwd:.3e}, AE decoder MACs/sample {dec_macs:.3e}", flush=True)


def generate(n, seed):
    s = np.random.default_rng(seed); opt.swap_ema(); ts = time.time()
    try: S = sample(net, n, shape, s, sched, clip=(a.space == "pixel"))
    finally: opt.swap_ema()
    ts = time.time() - ts
    if ae is not None: td = time.time(); S = np.concatenate([ae.decode(S[i:i + 128] / scale) for i in range(0, n, 128)]); ts += time.time() - td
    return S, ts


def score(S):
    st, ft = sample_stats(clf, to_mnist28(S)); st["fd"] = frechet(ft, ref_f); return st


evals = []; hist = []; Lacc, na = 0.0, 0; te = time.time(); train_s = 0.0
for step in range(1, a.steps + 1):
    ts_ = time.time(); idx = rng.integers(0, len(D), a.bs); x0 = D[idx]; t = rng.integers(0, a.T, a.bs); eps = rng.standard_normal(x0.shape).astype(np.float32)
    Lc = loss_and_grads(net, x0, t, eps, abar); gn = opt.step(); Lacc += Lc; na += 1; train_s += time.time() - ts_
    if step % 50 == 0 or step == a.steps:
        row = dict(step=step, loss=Lacc / na, grad_norm=gn, steps_per_s=na / (time.time() - te), train_s=train_s, elapsed_min=(time.time() - t0) / 60); hist.append(row); print(json.dumps(row), flush=True)
        if run:
            wn = float(np.sqrt(sum((p ** 2).sum() for _, p, _, _ in net.params()))); en = float(np.sqrt(sum((q ** 2).sum() for q in opt.ema)))
            run.log(dict(**row, last_batch_loss=Lc, lr=a.lr, ema_decay=a.ema, wnorm=wn, ema_wnorm=en, fwd_macs_per_sample=macs_fwd, train_macs_cum=3 * macs_fwd * a.bs * step,
                         data_std=float(x0.std()), t_mean=float(t.mean()), loss_hist=wandb.Histogram(np.asarray([float(((net.forward(x0[:8], np.full(8, b, np.float32)) - eps[:8]) ** 2).mean()) for b in range(0, a.T, a.T // 8)]))), step=step)
        Lacc, na, te = 0.0, 0, time.time()
    last = step == a.steps or (time.time() - t0) / 60 > a.deadline
    if step % a.eval_every == 0 or last:
        n = a.n_final if last else a.n_eval; S, ssec = generate(n, 1000 + step); r = score(S)
        r.update(step=step, train_s=train_s, n=n, sample_s=ssec, sample_s_per_img=ssec / n, train_macs=3 * macs_fwd * a.bs * step, sample_macs_per_img=macs_fwd * a.T + dec_macs); evals.append(r)
        print("EVAL", json.dumps(r), flush=True)
        if run: run.log({f"eval_{k}": v for k, v in r.items() if k != "step"}, step=step)
        json.dump(dict(args=vars(a), params=nparam, fwd_macs_per_sample=macs_fwd, dec_macs_per_sample=dec_macs, hist=hist, evals=evals, ref_stats=ref_stats, scale=scale), open(f"logs/diff_{a.tag}.json", "w"), indent=1)
    if last:
        if (time.time() - t0) / 60 > a.deadline and step < a.steps: print("deadline hit, stopping", flush=True)
        break
plt.imsave(f"figures/samples_{a.tag}.png", grid(S[:64]), cmap="gray")
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot([h["step"] for h in hist], [h["loss"] for h in hist]); ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("L_simple")
ax.set_title(f"{a.space}-space DDPM training loss (MNIST)"); plt.tight_layout(); plt.savefig(f"figures/training_loss_{a.tag}.png", dpi=130)
if run: run.log(dict(samples=wandb.Image(grid(S[:64]))), step=hist[-1]["step"]); run.finish()
