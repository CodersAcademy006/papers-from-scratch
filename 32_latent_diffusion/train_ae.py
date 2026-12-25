"""Stage 1: train the KL-regularised autoencoder on real MNIST, then encode the whole train set to latents.
usage: python train_ae.py [--smoke] --steps N --deadline MIN --wandb --tag name
Outputs: logs/ae_{tag}.npz (weights), logs/latents_{tag}.npz (mu for train set + scale), logs/ae_{tag}.json, figures/ae_recon_{tag}.png, ae_loss_{tag}.png"""
import time, json, argparse
from pathlib import Path
import numpy as np
from autoencoder import AE
from ddpm import Adam
from common import load_data, grid, wb

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--deadline", type=float, default=30)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--kl_w", type=float, default=1e-4); ap.add_argument("--zc", type=int, default=4)
ap.add_argument("--tag", default="main"); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); t0 = time.time()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Path("logs").mkdir(exist_ok=True); Path("figures").mkdir(exist_ok=True)
X, _, Xte, _ = load_data(512 if a.smoke else None)
rng = np.random.default_rng(a.seed); ae = AE(rng, zc=a.zc, kl_w=a.kl_w); opt = Adam(ae.params(), a.lr)
nparam = sum(p.size for _, p, _, _ in ae.params()); run = wb(a, "", f"ae-{a.tag}" + ("-smoke" if a.smoke else ""), dict(vars(a), params=nparam))
run_wandb = __import__('wandb') if run else None; hist = []; acc = np.zeros(2); na = 0; te = time.time(); xe = Xte[:64]
for step in range(1, a.steps + 1):
    x = X[rng.integers(0, len(X), a.bs)]; eps = rng.standard_normal((a.bs, a.zc, 8, 8)).astype(np.float32)
    rec, kl = ae.loss_and_grads(x, eps); gn = opt.step(); acc += (rec, kl); na += 1
    if step % 50 == 0 or step == a.steps:
        mu, lv = ae.encode(xe); rec_e = float(((ae.decode(mu) - xe) ** 2).mean())
        row = dict(step=step, rec=acc[0] / na, kl=acc[1] / na, test_rec_mu=rec_e, grad_norm=gn, steps_per_s=na / (time.time() - te), elapsed_min=(time.time() - t0) / 60); hist.append(row); print(json.dumps(row), flush=True)
        if run:
            wn = float(np.sqrt(sum((p ** 2).sum() for _, p, _, _ in ae.params())))
            run.log(dict(**row, wnorm=wn, lr=a.lr, kl_w=a.kl_w, mu_std=float(mu.std()), logvar_mean=float(lv.mean()), logvar_min=float(lv.min()), latent_abs_max=float(np.abs(mu).max()),
                         total_loss=row["rec"] + a.kl_w * row["kl"], psnr_test=float(10 * np.log10(4 / max(rec_e, 1e-12))), mu_hist=run_wandb.Histogram(mu.ravel())), step=step)
        acc[:] = 0; na = 0; te = time.time(); json.dump(hist, open(f"logs/ae_{a.tag}.json", "w"), indent=1)
    if (time.time() - t0) / 60 > a.deadline: print("deadline hit, stopping", flush=True); break
np.savez(f"logs/ae_{a.tag}.npz", **{n: p for n, p, _, _ in ae.params()})
# encode the full train set to mu, fix the scale factor (paper sec 4.1 / App. G: rescale latents to unit std)
t1 = time.time(); Z = np.concatenate([ae.encode(X[i:i + 500])[0] for i in range(0, len(X), 500)]); scale = float(1 / Z.std()); enc_s = time.time() - t1
np.savez(f"logs/latents_{a.tag}.npz", z=Z.astype(np.float32), scale=scale); print(f"latents {Z.shape} std {Z.std():.4f} scale {scale:.4f} encode {enc_s:.1f}s", flush=True)
xs = Xte[:32]; mu, _ = ae.encode(xs); xr = ae.decode(mu); full_te = float(np.mean([((ae.decode(ae.encode(Xte[i:i + 500])[0]) - Xte[i:i + 500]) ** 2).mean() for i in range(0, len(Xte), 500)]))
json.dump(dict(test_rec_mse_full=full_te, latent_shape=list(Z.shape[1:]), latent_std=float(Z.std()), scale=scale, params=nparam, encode_s=enc_s, steps=len(hist) and hist[-1]["step"]), open(f"logs/ae_summary_{a.tag}.json", "w"), indent=1)
fig, ax = plt.subplots(2, 1, figsize=(8, 4.2)); ax[0].imshow(grid(xs, 16), cmap="gray"); ax[0].set_title("test originals"); ax[1].imshow(grid(xr, 16), cmap="gray"); ax[1].set_title(f"reconstructions from 4x8x8 latents (test mse {full_te:.4f})")
for q in ax: q.axis("off")
plt.tight_layout(); plt.savefig(f"figures/ae_recon_{a.tag}.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot([h["step"] for h in hist], [h["rec"] for h in hist], label="train rec mse"); ax.plot([h["step"] for h in hist], [h["test_rec_mu"] for h in hist], label="test rec (mu)")
ax.set_yscale("log"); ax.set_xlabel("step"); ax.legend(); ax.set_title("autoencoder training"); plt.tight_layout(); plt.savefig(f"figures/ae_loss_{a.tag}.png", dpi=130)
if run: run.finish()
