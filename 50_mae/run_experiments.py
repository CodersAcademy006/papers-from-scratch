"""MAE on CIFAR-10: pretrain per config, linear probe on frozen encoder vs random-init encoder,
mask-ratio and normalised-vs-raw-target ablations, reconstruction grids, wandb.
usage: python run_experiments.py --tag local [--smoke] [--deadline-min M] [--no-wandb]"""
import argparse, json, os, resource, time, warnings
import numpy as np
from mae import MAE, patchify, unpatchify, random_masking, make_target, mae_loss, AdamW, lr_at
from cifar_data import load_cifar10

warnings.filterwarnings("ignore", message=".*encountered in matmul")  # macOS Accelerate spurious FP flags
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS, FIGS = os.path.join(HERE, "logs"), os.path.join(HERE, "figures")
CONFIGS = [("mr25_norm", 0.25, True), ("mr50_norm", 0.50, True), ("mr75_norm", 0.75, True),
           ("mr90_norm", 0.90, True), ("mr75_raw", 0.75, False)]
t_start = time.time()
logf = None


def log(s):
    line = f"[{time.time() - t_start:7.1f}s] {s}"
    print(line, flush=True)
    if logf: logf.write(line + "\n"); logf.flush()


def extract(m, X, bs=500):
    return np.concatenate([m.encode_full(X[i:i + bs]).mean(axis=1) for i in range(0, len(X), bs)])


def probe(m, Xtr, ytr, Xte, yte, steps=300, lr=0.05, wd=1e-4):
    """Frozen encoder -> mean-pooled tokens -> standardised -> softmax regression (Adam, full batch)."""
    ftr, fte = extract(m, Xtr), extract(m, Xte)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    W = np.zeros((ftr.shape[1], 10)); b = np.zeros(10)
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(10)[ytr]
    for t in range(1, steps + 1):
        z = ftr @ W + b; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        d = (p - Y) / len(ftr); gW = ftr.T @ d + wd * W; gb = d.sum(0)
        for g, mm, vv, par in ((gW, mW, vW, W), (gb, mb, vb, b)):
            mm *= 0.9; mm += 0.1 * g; vv *= 0.999; vv += 0.001 * g * g
            par -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    acc = lambda f, y: float(((f @ W + b).argmax(1) == y).mean())
    s = np.linalg.svd(ftr[:2000] - ftr[:2000].mean(0), compute_uv=False) ** 2
    pr = s / s.sum()
    return dict(train_acc=acc(ftr, ytr), test_acc=acc(fte, yte), feat_std=float(np.std(extract(m, Xte[:500]))),
                eff_rank=float(np.exp(-(pr * np.log(pr + 1e-12)).sum())))


def val_loss(m, Xv, ratio, norm, seed=123):
    rng = np.random.default_rng(seed); tot = 0.0; n = 0
    for i in range(0, len(Xv), 250):
        p = patchify(Xv[i:i + 250], m.P); ids, mask = random_masking(len(p), m.N, ratio, rng)
        tot += mae_loss(m.forward(p, ids), make_target(p, norm)[0], mask)[0] * len(p); n += len(p)
    return tot / n


def recon_grid(m, X, mean, std, ratio, norm, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    x = X[:8]; p = patchify(x, m.P); rng = np.random.default_rng(7)
    ids, mask = random_masking(8, m.N, ratio, rng)
    pred = m.forward(p, ids); _, mu, sd = make_target(p, norm)
    if norm: pred = pred * sd + mu
    rec = np.where(mask[..., None] > 0, pred, p)               # paste visible patches back
    mk = np.where(mask[..., None] > 0, 0.0, p)                  # hidden shown as 0 (channel-mean grey)
    img = lambda q: np.clip(unpatchify(q, 3, 32, 32, m.P) * std + mean, 0, 1).transpose(0, 2, 3, 1)
    fig, ax = plt.subplots(3, 8, figsize=(10, 4))
    for r, (q, name) in enumerate(((mk, "masked"), (rec, "reconstruction"), (p, "original"))):
        im = img(q)
        for c in range(8):
            ax[r, c].imshow(im[c]); ax[r, c].axis("off")
        ax[r, 0].set_title(name, fontsize=8, loc="left")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def pretrain(name, ratio, norm, a, data, run_id):
    Xtr, ytr, Xte, yte, mean, std = data
    m = MAE(D=a.D, depth=a.depth, heads=a.heads, dD=a.dD, ddepth=a.ddepth, dheads=a.heads, seed=a.seed)
    params = m.params(); opt = AdamW(params)
    n = len(Xtr); spe = n // a.bs; total = spe * a.epochs; step = 0
    rng = np.random.default_rng(a.seed + 1); hist = []
    wb = None
    if not a.no_wandb:
        import wandb
        wb = wandb.init(project=a.wandb_project, group=a.wandb_group, name=f"{run_id}_{name}", reinit=True,
                        dir=HERE, config=dict(name=name, mask_ratio=ratio, norm_target=norm, **vars(a), n_params=m.n_params()))
    log(f"== {name}: mask {ratio:.0%} norm_target={norm} params={m.n_params()} steps={total}")
    probe_sub = (Xtr[:a.quick_n], ytr[:a.quick_n], Xte[:a.quick_n], yte[:a.quick_n])
    truncated = False
    for ep in range(a.epochs):
        perm = rng.permutation(n); ls = []; t_ep = time.time()
        for s in range(spe):
            t0 = time.time()
            x = Xtr[perm[s * a.bs:(s + 1) * a.bs]]; p = patchify(x, m.P)
            ids, mask = random_masking(len(p), m.N, ratio, rng)
            tgt = make_target(p, norm)[0]
            pred = m.forward(p, ids); loss, dpred, per = mae_loss(pred, tgt, mask)
            m.backward(dpred); g = m.grads()
            lr = lr_at(step, total, a.lr, spe); gn = float(np.sqrt(sum((v ** 2).sum() for v in g.values())))
            before = float(np.sqrt(sum((v ** 2).sum() for v in params.values())))
            opt.step(params, g, lr); step += 1; ls.append(loss)
            if wb and step % a.log_every == 0:
                wb.log({"train/loss": loss, "train/lr": lr, "train/grad_norm": gn, "train/param_norm": before,
                        "train/update_ratio": lr * gn / before, "train/step_time_s": time.time() - t0,
                        "train/imgs_per_s": len(p) / (time.time() - t0), "train/target_std": float(tgt.std()),
                        "train/pred_std": float(pred.std()), "train/masked_patches": float(mask.sum() / len(p)),
                        "train/loss_masked_patch_hist": wandb.Histogram(per[mask > 0]),
                        "train/mask_token_norm": float(np.linalg.norm(m.mask_token)),
                        "sys/rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if os.uname().sysname == "Darwin" else 1024),
                        "train/epoch": ep + (s + 1) / spe}, step=step)
            if time.time() > a.deadline_t:
                truncated = True; break
        vl = val_loss(m, Xte[:a.quick_n], ratio, norm); q = probe(m, *probe_sub, steps=100)
        h = dict(epoch=ep + 1, train_loss=float(np.mean(ls)), val_loss=float(vl), quick_probe_test_acc=q["test_acc"],
                 quick_probe_train_acc=q["train_acc"], feat_std=q["feat_std"], eff_rank=q["eff_rank"], epoch_time_s=time.time() - t_ep)
        hist.append(h); log(f"  ep {ep + 1}/{a.epochs} train {h['train_loss']:.4f} val {vl:.4f} quick-probe {q['test_acc']:.3f} ({h['epoch_time_s']:.0f}s)")
        if wb: wb.log({f"epoch/{k}": v for k, v in h.items() if k != "epoch"} | {"epoch/index": ep + 1}, step=step)
        if truncated: log("  deadline hit, stopping this config"); break
    fin = probe(m, Xtr[:a.probe_n], ytr[:a.probe_n], Xte[:a.probe_n], yte[:a.probe_n], steps=a.probe_steps)
    log(f"  FINAL probe test acc {fin['test_acc']:.4f} (train {fin['train_acc']:.4f}) eff_rank {fin['eff_rank']:.1f}")
    gp = os.path.join(FIGS, f"{run_id}_recon_{name}.png")
    recon_grid(m, Xte, mean, std, ratio, norm, gp, f"{name}: val loss {hist[-1]['val_loss']:.4f}, probe {fin['test_acc']:.3f}")
    curve(hist, name, os.path.join(FIGS, f"{run_id}_curve_{name}.png"))
    if wb:
        import wandb
        wb.log({"final/lin_probe_test_acc": fin["test_acc"], "final/lin_probe_train_acc": fin["train_acc"],
                "final/eff_rank": fin["eff_rank"], "final/val_loss": hist[-1]["val_loss"],
                "final/reconstructions": wandb.Image(gp)}); wb.finish()
    json.dump(dict(name=name, ratio=ratio, norm=norm, hist=hist, final=fin, truncated=truncated, n_params=m.n_params()),
              open(os.path.join(LOGS, f"{run_id}_hist_{name}.json"), "w"), indent=1)
    return dict(name=name, ratio=ratio, norm=norm, final=fin, val_loss=hist[-1]["val_loss"], train_loss=hist[-1]["train_loss"],
                epochs_done=len(hist), truncated=truncated)


def curve(hist, name, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    e = [h["epoch"] for h in hist]; fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(e, [h["train_loss"] for h in hist], label="train"); ax[0].plot(e, [h["val_loss"] for h in hist], label="val (fixed mask)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("masked-patch MSE"); ax[0].legend(); ax[0].set_title(name)
    ax[1].plot(e, [h["quick_probe_test_acc"] for h in hist]); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("quick linear-probe test acc")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def summary(res, rand, a, run_id):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = ["| config | mask | target | epochs | val loss | probe test acc | gain vs random init |", "|---|---|---|---|---|---|---|"]
    for r in res:
        rows.append(f"| {r['name']} | {r['ratio']:.0%} | {'normalised' if r['norm'] else 'raw'} | {r['epochs_done']}{' (cut)' if r['truncated'] else ''} | "
                    f"{r['val_loss']:.4f} | {r['final']['test_acc']:.4f} | {r['final']['test_acc'] - rand['test_acc']:+.4f} |")
    rows.append(f"| random-init encoder | - | - | 0 | - | {rand['test_acc']:.4f} | 0 |")
    open(os.path.join(LOGS, f"{run_id}_summary.md"), "w").write("\n".join(rows) + "\n")
    json.dump(dict(args=vars(a), random_init=rand, runs=res), open(os.path.join(LOGS, f"{run_id}_results.json"), "w"), indent=1)
    log("\n" + "\n".join(rows))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    rr = [r for r in res if r["norm"]]
    ax[0].plot([r["ratio"] * 100 for r in rr], [r["final"]["test_acc"] for r in rr], "o-", label="MAE, normalised target")
    ax[0].axhline(rand["test_acc"], color="gray", ls="--", label="random-init encoder")
    ax[0].set_xlabel("mask ratio (%)"); ax[0].set_ylabel("linear-probe test acc"); ax[0].legend(fontsize=7); ax[0].set_title("mask ratio ablation")
    nm = [r for r in res if abs(r["ratio"] - 0.75) < 1e-9]
    ax[1].bar([("normalised" if r["norm"] else "raw") for r in nm], [r["final"]["test_acc"] for r in nm])
    ax[1].axhline(rand["test_acc"], color="gray", ls="--"); ax[1].set_ylabel("linear-probe test acc"); ax[1].set_title("target at 75% mask")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, f"{run_id}_ablation.png"), dpi=120); plt.close(fig)


def main():
    global logf
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="local"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=10000); ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--D", type=int, default=64); ap.add_argument("--depth", type=int, default=3); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dD", type=int, default=48); ap.add_argument("--ddepth", type=int, default=2)
    ap.add_argument("--probe-n", type=int, default=10000); ap.add_argument("--probe-steps", type=int, default=300)
    ap.add_argument("--quick-n", type=int, default=2000); ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--configs", default="all"); ap.add_argument("--deadline-min", type=float, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-project", default="papers-from-scratch"); ap.add_argument("--wandb-group", default="50_mae")
    a = ap.parse_args()
    if a.smoke:
        a.n_train, a.n_test, a.epochs, a.probe_n, a.quick_n, a.probe_steps = 640, 500, 2, 500, 300, 30
    a.deadline_t = time.time() + a.deadline_min * 60 if a.deadline_min else float("inf")
    run_id = ("smoke_" if a.smoke else "") + a.tag
    os.makedirs(LOGS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    logf = open(os.path.join(LOGS, f"{run_id}_run.log"), "w")
    log(f"args {vars(a)}")
    Xtr, ytr, Xte, yte, mean, std = load_cifar10()
    rs = np.random.default_rng(0)  # fixed class-mixed subsets: same arrays for every config
    itr, ite = rs.permutation(len(Xtr))[:a.n_train], rs.permutation(len(Xte))[:a.n_test]
    data = (Xtr[itr], ytr[itr], Xte[ite], yte[ite], mean, std)
    log(f"data train {data[0].shape} test {data[2].shape} class counts train {np.bincount(data[1]).tolist()}")
    m0 = MAE(D=a.D, depth=a.depth, heads=a.heads, dD=a.dD, ddepth=a.ddepth, dheads=a.heads, seed=a.seed)
    rand = probe(m0, data[0][:a.probe_n], data[1][:a.probe_n], data[2][:a.probe_n], data[3][:a.probe_n], steps=a.probe_steps)
    log(f"random-init encoder probe test acc {rand['test_acc']:.4f} (train {rand['train_acc']:.4f})")
    todo = CONFIGS if a.configs == "all" else [c for c in CONFIGS if c[0] in a.configs.split(",")]
    res = []
    for name, ratio, norm in todo:
        if time.time() > a.deadline_t:
            log(f"deadline: skipping {name}"); continue
        res.append(pretrain(name, ratio, norm, a, data, run_id))
    summary(res, rand, a, run_id)
    log("done")


if __name__ == "__main__":
    main()
