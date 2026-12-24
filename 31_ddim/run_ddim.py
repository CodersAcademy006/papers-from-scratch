"""DDIM experiments on the paper-30 DDPM (MNIST 32x32): eta x S sampling grid with honest metrics (no FID), inversion MSE vs S, slerp interpolation.
usage: python run_ddim.py [--smoke] --n 64 --Ss 10 20 50 100 --big_S 1000 --deadline 100 --tag local [--wandb]"""
import time, json, argparse
from pathlib import Path
import numpy as np
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--n", type=int, default=64); ap.add_argument("--n_big", type=int, default=32); ap.add_argument("--n_inv", type=int, default=32)
ap.add_argument("--Ss", type=int, nargs="+", default=[10, 20, 50, 100]); ap.add_argument("--big_S", type=int, default=0, help="also run this S (e.g. 1000) for eta 0 and 1 at the end")
ap.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0]); ap.add_argument("--deadline", type=float, default=100, help="minutes for the whole run")
ap.add_argument("--params", default=str(Path(__file__).resolve().parent / "logs" / "ddpm30_ema_params.npz")); ap.add_argument("--tag", default="local"); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.smoke: a.n, a.n_big, a.n_inv, a.Ss, a.big_S, a.etas = 8, 8, 4, [10, 20], 0, [0.0, 0.5, 1.0]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ddim import load_net, sample, encode, slerp
from mnist_data import load_mnist
Path("logs").mkdir(exist_ok=True); Path("figures").mkdir(exist_ok=True)
DL = T0 + a.deadline * 60; left = lambda: (DL - time.time()) / 60
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="31_ddim", name=f"ddim-{a.tag}" + ("-smoke" if a.smoke else ""), config=vars(a))
def wlog(d, step=None):  # step ignored: wandb auto-increments, mixed stage counters were dropping rows
    if run: run.log(d)
R = dict(args=vars(a), cells=[], inversion=[], interp=[]); save = lambda: json.dump(R, open(f"logs/results_{a.tag}.json", "w"), indent=1)
def pad(X): return np.pad(X.reshape(-1, 28, 28).astype(np.float32) * 2 - 1, ((0, 0), (2, 2), (2, 2)), constant_values=-1)[:, None]
Xtr, ytr, Xte, yte = load_mnist(); net = load_net(a.params)

# ---- stage 1: numpy MLP classifier on real MNIST (784-256-10), used only as a measuring stick
rng = np.random.default_rng(a.seed); W1 = rng.standard_normal((784, 256)) * 0.05; b1 = np.zeros(256); W2 = rng.standard_normal((256, 10)) * 0.05; b2 = np.zeros(10)
def fwd(x): h = np.maximum(x @ W1 + b1, 0); z = h @ W2 + b2; z = z - z.max(1, keepdims=True); p = np.exp(z); return h, p / p.sum(1, keepdims=True)
ntr = 2000 if a.smoke else 20000; vel = [np.zeros_like(q) for q in (W1, b1, W2, b2)]
for ep in range(1 if a.smoke else 3):
    perm = rng.permutation(ntr); Ls = []
    for i in range(0, ntr, 128):
        j = perm[i:i + 128]; x = Xtr[j]; h, p = fwd(x); Ls.append(-np.log(p[np.arange(len(j)), ytr[j]] + 1e-12).mean()); d = p.copy(); d[np.arange(len(j)), ytr[j]] -= 1; d /= len(j)
        gW2 = h.T @ d; gb2 = d.sum(0); dh = (d @ W2.T) * (h > 0); gW1 = x.T @ dh; gb1 = dh.sum(0)
        for k, (q, g) in enumerate(zip((W1, b1, W2, b2), (gW1, gb1, gW2, gb2))): vel[k] = 0.9 * vel[k] - 0.05 * g; q += vel[k]
    acc = float((fwd(Xte)[1].argmax(1) == yte).mean()); print(f"clf epoch {ep} loss {np.mean(Ls):.4f} test_acc {acc:.4f}", flush=True); wlog(dict(clf_loss=float(np.mean(Ls)), clf_test_acc=acc), step=ep)
R["clf_test_acc"] = acc
Xte_flat = Xte.astype(np.float32); te_sq = (Xte_flat ** 2).sum(1)
def metrics(img):  # img (n,1,32,32) in [-1,1] -> classifier + nearest-neighbour stats on the central 28x28 crop mapped to [0,1]
    x = ((np.clip(img[:, 0, 2:30, 2:30], -1, 1) + 1) / 2).reshape(len(img), -1).astype(np.float32); _, p = fwd(x.astype(np.float64)); pr = p.argmax(1)
    ent = float(-(p * np.log(p + 1e-12)).sum(1).mean()); hist = np.bincount(pr, minlength=10) / len(pr); bal = float(-(hist[hist > 0] * np.log(hist[hist > 0])).sum() / np.log(10))
    d2 = (x ** 2).sum(1)[:, None] + te_sq[None] - 2 * x @ Xte_flat.T; nn = np.sqrt(np.maximum(d2.min(1), 0))
    return dict(conf=float(p.max(1).mean()), entropy=ent, conf90=float((p.max(1) > 0.9).mean()), class_balance=bal, nn_dist=float(nn.mean()), pix_mean=float(x.mean()), pix_std=float(x.std()))
real = pad(Xtr[rng.permutation(60000)[:a.n]]); R["ref_real_train"] = metrics(real); R["ref_noise"] = metrics(np.random.default_rng(5).standard_normal((a.n, 1, 32, 32)).astype(np.float32))
print("ref real:", R["ref_real_train"], "\nref noise:", R["ref_noise"], flush=True); wlog({f"ref_real_{k}": v for k, v in R["ref_real_train"].items()})

def gridimg(x, nc):
    x = (np.clip(np.asarray(x)[:, 0], -1, 1) + 1) / 2; rows = [np.concatenate(list(x[r * nc:(r + 1) * nc]), 1) for r in range(len(x) // nc)]; return np.concatenate(rows, 0)

# ---- stage 2: eta x S grid, same x_T for every cell (paired comparison)
xT = np.random.default_rng(a.seed + 1).standard_normal((a.n, 1, 32, 32)).astype(np.float32); outs = {}; samp_rng = lambda e, S: np.random.default_rng(1000 + int(e * 100) + S)
cells = [(e, S, a.n) for S in a.Ss for e in a.etas]
if a.big_S: cells += [(e, a.big_S, a.n_big) for e in (0.0, 1.0)]  # ponytail: S=1000 only for eta 0 and 1 at n_big, cost ceiling on Kaggle CPU; run last
big = [c for c in cells if c[1] == a.big_S and a.big_S]; cells = [c for c in cells if c not in big]
def do_cells(cl, ci0):
    for ci, (eta, S, n) in enumerate(cl, ci0):
        if left() < (0.3 if a.smoke else min(3, .05 * a.deadline)): print("deadline: skipping remaining cells", flush=True); return False
        t0 = time.time(); x = sample(net, xT[:n], S, eta, samp_rng(eta, S), deadline=DL - 60)
        if x is None: print("deadline hit inside sampler", flush=True); return False
        outs[(eta, S)] = x; m = metrics(x); m.update(eta=eta, S=S, n=n, nfe=S, secs=time.time() - t0, cell=ci, elapsed_min=(time.time() - T0) / 60); R["cells"].append(m); save()
        print(json.dumps(m), flush=True); wlog(m, step=ci)
    return True
ok = do_cells(cells, 0)

# ---- stage 3: inversion (encode real test digits to x_T, decode with eta=0), per-dim MSE vs S
xr = pad(Xte[:a.n_inv]); invS = list(a.Ss) + ([a.big_S] if a.big_S else [])
for S in invS:
    if S == a.big_S: continue  # big S inversion runs after everything else
    if left() < (0.3 if a.smoke else min(8, .1 * a.deadline)): print("deadline: skipping inversion S", S, flush=True); break
    t0 = time.time(); z = encode(net, xr[:a.n_inv], S); rec = sample(net, z, S, 0.0, clip=False, deadline=DL - 60)
    if rec is None: break
    r = dict(S=S, n=a.n_inv, recon_mse=float(((rec - xr[:a.n_inv]) ** 2).mean()), latent_mean=float(z.mean()), latent_std=float(z.std()), secs=time.time() - t0); R["inversion"].append(r); save(); print(json.dumps(r), flush=True)
    wlog(dict(recon_S=S, recon_mse=r["recon_mse"], latent_std=r["latent_std"], latent_mean=r["latent_mean"]))
    k8 = min(8, a.n_inv)
    if S == invS[min(2, len(invS) - 1)]: plt.imsave(f"figures/recon_S{S}_{a.tag}.png", np.concatenate([gridimg(xr[:k8], k8), gridimg(np.clip(rec[:k8], -1, 1), k8)], 0), cmap="gray")

# ---- stage 4: slerp vs linear interpolation in x_T (eta=0), and interpolation between encoded real digits
if left() > (0.3 if a.smoke else min(5, .1 * a.deadline)):
    S = 10 if a.smoke else 50; g = np.random.default_rng(a.seed + 9); z0, z1 = g.standard_normal((2, 1, 32, 32)).astype(np.float32), g.standard_normal((2, 1, 32, 32)).astype(np.float32); al = np.linspace(0, 1, 9)
    rows = {}
    for name in ("slerp", "linear"):
        zs = np.stack([slerp(z0, z1, a_) if name == "slerp" else ((1 - a_) * z0 + a_ * z1).astype(np.float32) for a_ in al])  # (9,2,1,32,32)
        rows[name] = [sample(net, zs[:, k], S, 0.0) for k in range(2)]; R["interp"].append(dict(kind=name, S=S, latent_norm_mid=float(np.linalg.norm(zs[4].reshape(2, -1), axis=1).mean()), **{"mid_" + k: v for k, v in metrics(rows[name][0][3:6]).items()}))
        wlog({f"interp_{name}_mid_conf": R["interp"][-1]["mid_conf"], f"interp_{name}_latent_norm_mid": R["interp"][-1]["latent_norm_mid"]})
    plt.imsave(f"figures/interp_slerp_vs_linear_{a.tag}.png", np.concatenate([gridimg(rows[nm][k], 9) for nm in ("slerp", "linear") for k in range(2)], 0), cmap="gray")
    if left() > (0.3 if a.smoke else min(4, .08 * a.deadline)):
        zr = encode(net, xr[:2], S); zi = np.concatenate([slerp(zr[:1], zr[1:2], a_) for a_ in al]); di = sample(net, zi, S, 0.0); plt.imsave(f"figures/interp_real_{a.tag}.png", gridimg(np.concatenate([xr[:1], di, xr[1:2]]), 11), cmap="gray")
        R["interp"].append(dict(kind="real_slerp", S=S, **{"mid_" + k: v for k, v in metrics(di[3:6]).items()}))

# ---- stage 5: S=big_S cells and big-S inversion (cost ceiling), then consistency + figures
if big and ok: do_cells(big, len(cells))
if a.big_S and left() > min(6, .1 * a.deadline):
    n = min(8, a.n_inv); t0 = time.time(); z = encode(net, xr[:n], a.big_S); rec = sample(net, z, a.big_S, 0.0, clip=False, deadline=DL - 60)
    if rec is not None:
        r = dict(S=a.big_S, n=n, recon_mse=float(((rec - xr[:n]) ** 2).mean()), latent_mean=float(z.mean()), latent_std=float(z.std()), secs=time.time() - t0); R["inversion"].append(r); print(json.dumps(r), flush=True); wlog(dict(recon_S=a.big_S, recon_mse=r["recon_mse"], latent_std=r["latent_std"]))
e0 = sorted(S for (e, S) in outs if e == 0.0)  # consistency: MSE of eta=0 output to the eta=0 output at the largest S done (high-level features fixed by x_T, paper Sec 5.2)
if len(e0) > 1:
    ref = outs[(0.0, e0[-1])]; R["consistency_ref_S"] = e0[-1]
    for c in R["cells"]:
        if c["eta"] == 0.0: o = outs[(0.0, c["S"])]; k = min(len(o), len(ref)); c["mse_to_ref_S"] = float(((o[:k] - ref[:k]) ** 2).mean()); wlog(dict(eta0_S=c["S"], eta0_mse_to_ref=c["mse_to_ref_S"]))
for eta in a.etas:
    keys = [(eta, S) for S in a.Ss if (eta, S) in outs]
    if not keys: continue
    k = min(8, a.n); img = np.concatenate([gridimg(outs[kk][:k], k) for kk in keys], 0); plt.figure(figsize=(k * 0.9, len(keys) * 0.95)); plt.imshow(img, cmap="gray"); plt.axis("off")
    plt.title(f"eta={eta}, rows S={[kk[1] for kk in keys]}", fontsize=8); plt.tight_layout(); plt.savefig(f"figures/samples_eta{eta}_{a.tag}.png", dpi=110); plt.close()
    if run: run.log({f"samples_eta{eta}": wandb.Image(img)})
if R["cells"]:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for eta in a.etas:
        cs = [c for c in R["cells"] if c["eta"] == eta]
        for i, key in enumerate(["conf", "class_balance", "nn_dist"]): ax[i].plot([c["S"] for c in cs], [c[key] for c in cs], "o-", label=f"eta={eta}")
    for i, (key, t) in enumerate([("conf", "classifier confidence"), ("class_balance", "class balance (1=uniform)"), ("nn_dist", "NN L2 to MNIST test")]):
        ax[i].set_xscale("log"); ax[i].set_xlabel("S (steps)"); ax[i].set_title(t); ax[i].axhline(R["ref_real_train"][key], color="k", ls=":", label="real train")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"figures/quality_vs_S_{a.tag}.png", dpi=130); plt.close()
if R["inversion"]:
    plt.figure(figsize=(4.5, 3.4)); plt.plot([r["S"] for r in R["inversion"]], [r["recon_mse"] for r in R["inversion"]], "o-"); plt.xscale("log"); plt.yscale("log"); plt.xlabel("S"); plt.ylabel("per-dim MSE")
    plt.title("DDIM encode+decode reconstruction"); plt.tight_layout(); plt.savefig(f"figures/recon_vs_S_{a.tag}.png", dpi=130); plt.close()
R["total_min"] = (time.time() - T0) / 60; save(); print("done", R["total_min"], "min", flush=True)
if run: run.log(dict(total_min=R["total_min"])); run.finish()
