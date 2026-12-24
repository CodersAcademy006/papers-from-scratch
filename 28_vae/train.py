"""
Train the AEVB VAE on real MNIST (numpy, Adagrad, batch 100, L=1).

Per run saves: logs/history_<tag>.json, logs/train_<tag>.log,
figures/training_curve_<tag>.png, checkpoints/<tag>.npz (gitignored).
Logs live to wandb (project papers-from-scratch, group 28_vae); falls back to
offline mode if online init fails.

--smoke runs the whole code path (train steps, eval, wandb, checkpoint, figure)
on a few hundred real images for a few steps.
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mnist_data import load_mnist
from vae import VAE, Adagrad

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR, LOGDIR, CKDIR = (os.path.join(HERE, d) for d in ("figures", "logs", "checkpoints"))


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--hidden", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--n-train", type=int, default=60000)
    p.add_argument("--binarize", action="store_true",
                   help="stochastic binarisation (true likelihood); default = paper-style gray targets")
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200, help="steps")
    p.add_argument("--deadline-sec", type=float, default=4500.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-project", default="papers-from-scratch")
    p.add_argument("--wandb-group", default="28_vae")
    a = p.parse_args(argv)
    a.tag = a.tag or f"nz{a.nz}" + ("_bin" if a.binarize else "")
    return a


def evaluate(model, X, rng_seed, binarize, chunk=2000):
    """Single-sample ELBO terms on X (nats/datapoint), fixed noise seed."""
    rng = np.random.default_rng(rng_seed)
    rec, kl_dim, mus = 0.0, np.zeros(model.n_z), []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        if binarize:
            x = (rng.uniform(size=x.shape) < x).astype(np.float64)
        eps = rng.normal(size=(len(x), model.n_z))
        r, k = model.forward(x, eps)
        rec += r.sum()
        kl_dim += k.sum(0)
        mus.append(model.cache[3])
    n = len(X)
    kl_dim /= n
    mus = np.concatenate(mus)
    return dict(recon=rec / n, kl=float(kl_dim.sum()), elbo=-(rec / n + kl_dim.sum()),
                kl_dim=kl_dim, mu_var=mus.var(0), mean_abs_mu=float(np.abs(mus).mean()))


def init_wandb(a, config):
    if a.no_wandb:
        return None
    import wandb
    try:
        return wandb.init(project=a.wandb_project, group=a.wandb_group, name=a.tag,
                          config=config, reinit=True,
                          settings=wandb.Settings(init_timeout=60))
    except Exception as e:  # noqa: BLE001 -- documented fallback, printed loudly
        print(f"WANDB ONLINE FAILED ({e}); falling back to OFFLINE mode", flush=True)
        os.environ["WANDB_MODE"] = "offline"
        return wandb.init(project=a.wandb_project, group=a.wandb_group, name=a.tag,
                          config=dict(config, wandb_fallback="offline"), reinit=True)


def train(a):
    t_start = time.time()
    for d in (FIGDIR, LOGDIR, CKDIR):
        os.makedirs(d, exist_ok=True)
    Xtr, ytr, Xte, yte = load_mnist()
    if a.smoke:
        Xtr, Xte = Xtr[:1000], Xte[:500]
        a.epochs, a.eval_every, a.tag = 1, 3, a.tag + "_smoke"
    Xtr = Xtr[:a.n_train]
    N = len(Xtr)
    wd = 1.0 / N                                  # N(0, I) prior on weights, per-datapoint loss
    rng = np.random.default_rng(a.seed + 1)
    model = VAE(n_hidden=a.hidden, n_z=a.nz, seed=a.seed)
    opt = Adagrad(model.p, a.lr)
    steps_per_epoch = N // a.batch_size
    config = dict(vars(a), n_params=model.n_params(), steps_per_epoch=steps_per_epoch,
                  weight_decay=wd, paper="arXiv:1312.6114", machine="numpy CPU")
    run = init_wandb(a, config)
    logf = open(os.path.join(LOGDIR, f"train_{a.tag}.log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(json.dumps(config, default=str))
    log(f"{model.n_params()} params, {steps_per_epoch} steps/epoch")

    hist = {k: [] for k in ("step", "samples", "train_elbo", "test_elbo", "train_recon", "train_kl",
                            "test_recon", "test_kl", "active_units", "sec")}
    hist["kl_dim_final"] = None
    Xtr_eval = Xtr[:10000]
    step, run_stats, stopped = 0, [], False

    def do_eval():
        tr = evaluate(model, Xtr_eval, 123, a.binarize)
        te = evaluate(model, Xte, 456, a.binarize)
        au = int((te["mu_var"] > 0.01).sum())
        for k, v in (("step", step), ("samples", step * a.batch_size), ("train_elbo", tr["elbo"]),
                     ("test_elbo", te["elbo"]), ("train_recon", tr["recon"]), ("train_kl", tr["kl"]),
                     ("test_recon", te["recon"]), ("test_kl", te["kl"]), ("active_units", au),
                     ("sec", time.time() - t_start)):
            hist[k].append(v)
        hist["kl_dim_final"] = te["kl_dim"].tolist()
        log(f"step {step:6d} samples {step * a.batch_size:9d} | train ELBO {tr['elbo']:9.3f} "
            f"test ELBO {te['elbo']:9.3f} (recon {te['recon']:.2f} kl {te['kl']:.2f}) AU {au}/{a.nz} "
            f"| {time.time() - t_start:6.1f}s")
        if run:
            import wandb
            run.log({"eval/train_elbo": tr["elbo"], "eval/test_elbo": te["elbo"],
                     "eval/test_recon": te["recon"], "eval/test_kl": te["kl"],
                     "eval/train_recon": tr["recon"], "eval/train_kl": tr["kl"],
                     "eval/gen_gap": tr["elbo"] - te["elbo"], "eval/active_units": au,
                     "eval/kl_dim_max": float(te["kl_dim"].max()),
                     "eval/kl_dim_min": float(te["kl_dim"].min()),
                     "eval/mean_abs_mu": te["mean_abs_mu"],
                     "eval/kl_per_dim": wandb.Histogram(te["kl_dim"]),
                     "eval/mu_var_per_dim": wandb.Histogram(te["mu_var"])}, step=step)

    do_eval()
    for epoch in range(a.epochs):
        perm = rng.permutation(N)
        for bi in range(steps_per_epoch):
            x = Xtr[perm[bi * a.batch_size:(bi + 1) * a.batch_size]]
            if a.binarize:
                x = (rng.uniform(size=x.shape) < x).astype(np.float64)
            eps = rng.normal(size=(len(x), a.nz))
            t0 = time.time()
            recon, kl = model.forward(x, eps)
            G = model.backward(wd)
            gn_enc = np.sqrt(sum((G[k] ** 2).sum() for k in ("W1", "b1", "Wm", "bm", "Wl", "bl")))
            gn_dec = np.sqrt(sum((G[k] ** 2).sum() for k in ("W2", "b2", "W3", "b3")))
            opt.step(model.p, G)
            step += 1
            if not (np.isfinite(recon).all() and np.isfinite(kl).all()):
                raise FloatingPointError(f"non-finite loss at step {step}")
            if run and (step % 20 == 0 or step == 1):
                lv = model.cache[4]
                run.log({"train/neg_elbo": float((recon + kl.sum(1)).mean()),
                         "train/recon": float(recon.mean()), "train/kl": float(kl.sum(1).mean()),
                         "train/grad_norm_enc": float(gn_enc), "train/grad_norm_dec": float(gn_dec),
                         "train/param_norm": float(np.sqrt(sum((v ** 2).sum() for v in model.p.values()))),
                         "train/mean_sigma": float(np.exp(0.5 * lv).mean()),
                         "train/samples_seen": step * a.batch_size, "train/epoch": step / steps_per_epoch,
                         "train/throughput_samples_per_s": len(x) / (time.time() - t0),
                         "train/lr": a.lr}, step=step)
            if step % a.eval_every == 0:
                do_eval()
            if time.time() - t_start > a.deadline_sec:
                log(f"DEADLINE {a.deadline_sec}s hit at step {step}; saving partial run")
                stopped = True
                break
        if stopped:
            break
    if hist["step"][-1] != step:
        do_eval()
    hist["stopped_by_deadline"] = stopped
    hist["config"] = {k: v for k, v in config.items()}
    with open(os.path.join(LOGDIR, f"history_{a.tag}.json"), "w") as f:
        json.dump(hist, f, default=float)
    np.savez(os.path.join(CKDIR, f"{a.tag}.npz"), **model.p)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    s = np.array(hist["samples"][1:])
    ax[0].semilogx(s, hist["train_elbo"][1:], label="train (10k)")
    ax[0].semilogx(s, hist["test_elbo"][1:], label="test (10k)")
    ax[0].set(xlabel="training samples evaluated", ylabel="ELBO (nats)", title=f"{a.tag}: lower bound")
    ax[0].legend()
    ax[1].bar(np.arange(a.nz), hist["kl_dim_final"], color="#1565C0")
    ax[1].set(xlabel="latent dimension", ylabel="KL (nats)", title="test KL per latent dim")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"training_curve_{a.tag}.png"), dpi=130)
    plt.close(fig)
    log(f"final test ELBO {hist['test_elbo'][-1]:.3f} nats, {time.time() - t_start:.1f}s")
    if run:
        run.summary["final_test_elbo"] = hist["test_elbo"][-1]
        run.finish()
    return model, hist


if __name__ == "__main__":
    train(get_args())
