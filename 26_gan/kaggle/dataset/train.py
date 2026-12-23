"""
Algorithm 1 of Goodfellow et al. 2014 on real MNIST. k D steps per G step, minibatch SGD
with momentum, saturating ("minimax") or non-saturating G loss.
Writes: logs/train_<tag>.log, logs/hist_<tag>.json, figures/samples_<tag>/epoch_XX.png,
checkpoints/<tag>.npz (gitignored). Live wandb logging (offline fallback).
"""
import argparse, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import layers
layers.DTYPE = np.float32  # 2x faster on CPU; gradchecks are float64
import gan, metrics
from mnist_data import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))


def grid(x, n=10):
    m = len(x) // n
    return x[:m * n].reshape(m, n, 28, 28).transpose(0, 2, 1, 3).reshape(m * 28, n * 28)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", default="run")
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--k", type=int, default=1)
    a.add_argument("--loss", default="nonsat", choices=["nonsat", "minimax"])
    a.add_argument("--batch", type=int, default=100)
    a.add_argument("--lr_d", type=float, default=0.1)
    a.add_argument("--lr_g", type=float, default=0.1)
    a.add_argument("--mom0", type=float, default=0.5)
    a.add_argument("--mom1", type=float, default=0.7)
    a.add_argument("--lr_decay", type=float, default=1.0, help="per-epoch multiplicative lr decay")
    a.add_argument("--g_hidden", type=int, default=1200)
    a.add_argument("--d_units", type=int, default=240)
    a.add_argument("--zdim", type=int, default=100)
    a.add_argument("--keep_in", type=float, default=0.8)
    a.add_argument("--keep_hid", type=float, default=0.5)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--deadline_min", type=float, default=9.0, help="whole-run wall clock limit")
    a.add_argument("--max_iters", type=int, default=0, help="smoke: stop each epoch after N iters")
    a.add_argument("--eval_n", type=int, default=2000, help="per-epoch Parzen sample/val/test size")
    a.add_argument("--final_n", type=int, default=10000)
    a.add_argument("--no_final", action="store_true")
    a.add_argument("--no_wandb", action="store_true")
    a.add_argument("--wandb_offline", action="store_true")
    a.add_argument("--group", default="26_gan")
    args = a.parse_args()
    t_start, deadline = time.time(), time.time() + args.deadline_min * 60
    os.makedirs(f"{HERE}/logs", exist_ok=True); os.makedirs(f"{HERE}/checkpoints", exist_ok=True)
    gdir = f"{HERE}/figures/samples_{args.tag}"; os.makedirs(gdir, exist_ok=True)
    logf = open(f"{HERE}/logs/train_{args.tag}.log", "w")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    Xall, yall, Xte, yte = load_mnist()
    Xall, Xte = Xall.astype(np.float32), Xte.astype(np.float32)
    X, Xval, ytr = Xall[:50000], Xall[50000:], yall[:50000]  # paper: held-out validation for sigma
    rng = np.random.default_rng(args.seed)
    G = gan.build_G(rng, args.zdim, (args.g_hidden, args.g_hidden))
    D = gan.build_D(rng, units=(args.d_units, args.d_units), keep_in=args.keep_in, keep_hid=args.keep_hid)
    optD = gan.SGDMomentum(D, args.lr_d, args.mom0)
    optG = gan.SGDMomentum(G, args.lr_g, args.mom0)
    clf, clf_acc = metrics.get_classifier(Xall[:50000], ytr, Xte, yte, f"{HERE}/checkpoints")
    log(f"args {json.dumps(vars(args))}")
    log(f"classifier test acc {clf_acc:.4f} (own numpy MLP, real labels)")
    n_params = lambda n: sum(p.size for _, p, _, _ in n.params())
    log(f"params G {n_params(G)} D {n_params(D)}")

    run = None
    if not args.no_wandb:
        try:
            import wandb
            if args.wandb_offline:
                os.environ["WANDB_MODE"] = "offline"
            run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university",
                             group=args.group, name=args.tag, config=vars(args), reinit=True,
                             settings=wandb.Settings(init_timeout=45))
            log(f"wandb: {run.url if not run.offline else 'OFFLINE ' + run.dir}")
        except Exception as e:  # wandb must never kill training
            log(f"wandb init failed ({e!r}); retrying offline")
            try:
                os.environ["WANDB_MODE"] = "offline"
                import wandb
                run = wandb.init(project="papers-from-scratch", group=args.group, name=args.tag,
                                 config=vars(args), reinit=True)
                log(f"wandb OFFLINE run dir {run.dir}")
            except Exception as e2:
                log(f"wandb offline failed too ({e2!r}); continuing without wandb"); run = None
    wlog = (lambda d, step: run.log(d, step=step)) if run else (lambda d, step: None)

    zfix = gan.sample_z(np.random.default_rng(123), 100, args.zdim)
    zeval = np.random.default_rng(321)
    hist = []  # one dict per epoch
    it, steps_per_epoch = 0, len(X) // args.batch
    run_acc = {}
    stopped = None
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        frac = (ep - 1) / max(args.epochs - 1, 1)
        mom = args.mom0 + (args.mom1 - args.mom0) * frac
        lr_scale = args.lr_decay ** (ep - 1)
        optD.mu = optG.mu = mom; optD.lr = args.lr_d * lr_scale; optG.lr = args.lr_g * lr_scale
        perm = rng.permutation(len(X))
        acc = {k: [] for k in ("lossD", "lossD_real", "lossD_fake", "lossG", "Dx", "DGz_d", "DGz_g",
                               "accD_real", "accD_fake", "gnD", "gnG")}
        n_it = steps_per_epoch if not args.max_iters else min(args.max_iters, steps_per_epoch)
        for bi in range(n_it):
            if time.time() > deadline:
                stopped = f"deadline hit in epoch {ep} iter {bi}"; break
            # ---- k discriminator steps (D ascends V) ----
            for j in range(args.k):
                b = perm[((bi * args.k + j) % steps_per_epoch) * args.batch:][:args.batch]
                xr = X[b]
                xf = G.forward(gan.sample_z(rng, args.batch, args.zdim))
                lD, lr_, lf_, lgr, lgf = gan.d_loss_and_grads(D, xr, xf)
                gnD = optD.grad_norm(); optD.step()
            # ---- one generator step ----
            lG, lgg, xg = gan.g_loss_and_grads(G, D, gan.sample_z(rng, args.batch, args.zdim), args.loss)
            gnG = optG.grad_norm(); optG.step()
            row = dict(lossD=lD, lossD_real=lr_, lossD_fake=lf_, lossG=lG,
                       Dx=gan.sigmoid(lgr).mean(), DGz_d=gan.sigmoid(lgf).mean(), DGz_g=gan.sigmoid(lgg).mean(),
                       accD_real=(lgr > 0).mean(), accD_fake=(lgf < 0).mean(), gnD=gnD, gnG=gnG)
            if not all(np.isfinite(v) for v in row.values()) or lD > 1e4:
                stopped = f"DIVERGED (non-finite or lossD>1e4) at epoch {ep} iter {bi}: {row}"; break
            for k_, v in row.items():
                acc[k_].append(v)
            it += 1
            if it % 25 == 0:
                wlog({f"iter/{k_}": float(v) for k_, v in row.items()} | {
                    "iter/G_out_mean": float(xg.mean()), "iter/G_out_std": float(xg.std()),
                    "iter/G_out_saturated_frac": float(((xg < 0.02) | (xg > 0.98)).mean()),
                    "iter/paramnorm_D": gan.param_norm(D), "iter/paramnorm_G": gan.param_norm(G),
                    "iter/lr_d": optD.lr, "iter/momentum": mom, "iter/epoch_frac": ep - 1 + bi / n_it}, it)
        if stopped and not acc["lossD"]:
            log(f"STOP: {stopped}"); break
        # ---- end-of-epoch evaluation (all stages are bounded: fixed small n) ----
        G.set_train(False)
        zs = gan.sample_z(zeval, args.eval_n, args.zdim); S = G.forward(zs)
        pz = metrics.parzen_score(S, Xval[:args.eval_n], Xte[:args.eval_n])
        mem, _, _ = metrics.memorisation_stats(S[:500], X, Xte[:500])
        div = metrics.mean_pairwise(S[:1000]); div_real = metrics.mean_pairwise(Xte[:1000])
        cs, chist = metrics.class_stats(clf, S)
        fixed = G.forward(zfix)
        # D on held-out real vs samples, dropout off (honest D accuracy)
        D.set_train(False)
        pr = gan.sigmoid(D.forward(Xte[:1000])[:, 0]); pf = gan.sigmoid(D.forward(S[:1000])[:, 0])
        D.set_train(True); G.set_train(True)
        e = {k_: float(np.mean(v)) for k_, v in acc.items()}
        e.update(epoch=ep, iters=it, sec=time.time() - t0, momentum=mom, parzen_ll=pz["test_ll"],
                 parzen_sigma=pz["sigma"], parzen_val_ll=pz["val_ll"], parzen_se=pz["test_se"],
                 sigma_at_edge=pz["at_grid_edge"], pairwise=div, pairwise_real=div_real,
                 pairwise_ratio=div / div_real, eval_Dreal=float(pr.mean()), eval_Dfake=float(pf.mean()),
                 eval_D_acc=float(((pr > .5).mean() + (pf < .5).mean()) / 2), **mem, **cs,
                 class_hist=chist.tolist())
        hist.append(e)
        plt.imsave(f"{gdir}/epoch_{ep:03d}.png", grid(fixed), cmap="gray", vmin=0, vmax=1)
        wl = {f"epoch/{k_}": v for k_, v in e.items() if k_ != "class_hist"}
        for c in range(10):
            wl[f"epoch/class_frac_{c}"] = float(chist[c])
        import wandb as _w  # only for Image/Table; guarded by run
        if run:
            wl["samples"] = _w.Image(f"{gdir}/epoch_{ep:03d}.png", caption=f"epoch {ep}, fixed z")
        wlog(wl, it)
        log(f"ep {ep:3d} it {it:6d} {e['sec']:5.1f}s | lossD {e['lossD']:.3f} lossG {e['lossG']:.3f} "
            f"D(x) {e['Dx']:.2f} D(G) {e['DGz_d']:.2f}/{e['DGz_g']:.2f} gnD {e['gnD']:.3f} gnG {e['gnG']:.3f} | "
            f"parzen {pz['test_ll']:.1f}+-{pz['test_se']:.1f} s={pz['sigma']:.3f} | nn_ratio {mem['nn_ratio']:.2f} "
            f"pair {div / div_real:.2f} cls_ent {cs['class_entropy']:.2f} classes {cs['n_classes_hit']}")
        json.dump(hist, open(f"{HERE}/logs/hist_{args.tag}.json", "w"))
        if stopped:
            log(f"STOP: {stopped}"); break
        if time.time() > deadline:
            stopped = "deadline"; log("STOP: deadline"); break

    # ---- final full-size evaluation ----
    final = {}
    if not args.no_final and hist:
        G.set_train(False)
        n = args.final_n
        S = G.forward(gan.sample_z(np.random.default_rng(999), n, args.zdim))
        t0 = time.time()
        pz = metrics.parzen_score(S, Xval[:n], Xte[:n])
        log(f"FINAL Parzen n={n}: {pz} ({time.time() - t0:.0f}s)")
        mem, ds, idx = metrics.memorisation_stats(S[:2000], X, Xte[:2000])
        cs, chist = metrics.class_stats(clf, S)
        final = dict(parzen=pz, mem=mem, cls=cs, class_hist=chist.tolist(), stopped=stopped,
                     wall_sec=time.time() - t_start)
        log(f"FINAL mem {mem} cls {cs}")
        np.savez(f"{HERE}/checkpoints/{args.tag}.npz", S=S[:2000], nn_idx=idx, nn_d=ds,
                 **{f"G{n_}": p for n_, p, _, _ in G.params()}, **{f"D{n_}": p for n_, p, _, _ in D.params()})
        json.dump(final, open(f"{HERE}/logs/final_{args.tag}.json", "w"))
        if run:
            run.summary.update({f"final/parzen_{k_}": v for k_, v in pz.items()})
            run.summary.update({f"final/mem_{k_}": v for k_, v in mem.items()})
    if run:
        run.finish()
    log(f"done in {time.time() - t_start:.0f}s, stopped={stopped}")


if __name__ == "__main__":
    main()
