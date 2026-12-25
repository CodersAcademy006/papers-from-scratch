"""
Appendix D marginal-likelihood estimator on a 3-D-latent, 100-hidden-unit VAE
(the paper's Figure 3 setting), on real MNIST test images.

  1. sample z ~ p(z|x) with Hybrid Monte Carlo using grad_z log p(z) + log p(x|z)
  2. fit a density q(z) (full-covariance Gaussian) to those samples
  3. draw NEW posterior samples, p(x) ~= ( mean_l q(z_l) / (p(z_l) p(x|z_l)) )^-1

Per datapoint: C parallel chains, per-datapoint leapfrog step size adapted during
burn-in towards ~80% acceptance, then frozen. Fit set and estimate set are
disjoint (different thinned iterations). Cross-checks: the ELBO (must be below)
and an encoder-proposal importance-sampling estimate (should be close).
Figure: figures/marginal_ll.png
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mnist_data import load_mnist
from manifold import load_model
from train import CKDIR, FIGDIR, LOGDIR, evaluate, get_args, train


def logmeanexp(a, axis=-1):
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).mean(axis, keepdims=True))).squeeze(axis)


def hmc_posterior(m, X, C, n_burn, n_keep, thin, n_leap, rng, init="encoder"):
    """Returns samples (nx, n_keep*C... as (nx, S, J)) and final accept rate."""
    nx, J = len(X), m.n_z
    x = np.repeat(X, C, axis=0)
    # init at the encoder's posterior (over-dispersed x2). Any start is valid MCMC; the old prior
    # start trapped chains in a spurious far-tail mode (log joint ~ -221 vs -124), see JOURNAL.
    _, mu0, lv0 = m.encode(X)
    z = rng.normal(size=(nx * C, J)) if init == "prior" else np.repeat(mu0, C, axis=0) + 2 * np.exp(0.5 * np.repeat(lv0, C, axis=0)) * rng.normal(size=(nx * C, J))
    step = np.full((nx, 1, 1), 0.1)
    out, acc_hist = [], []
    for it in range(n_burn + n_keep * thin):
        s = np.repeat(step.reshape(nx, 1), C, axis=1).reshape(-1, 1)
        p = rng.normal(size=z.shape)
        h0 = -m.log_joint(x, z) + 0.5 * (p ** 2).sum(1)
        zn, pn = z.copy(), p.copy()
        pn += 0.5 * s * m.grad_log_joint_z(x, zn)
        for l in range(n_leap):
            zn += s * pn
            g = m.grad_log_joint_z(x, zn)
            pn += (s if l < n_leap - 1 else 0.5 * s) * g
        h1 = -m.log_joint(x, zn) + 0.5 * (pn ** 2).sum(1)
        ok = np.log(rng.uniform(size=len(z))) < (h0 - h1)
        ok &= np.isfinite(h1)
        z = np.where(ok[:, None], zn, z)
        acc = ok.reshape(nx, C).mean(1)
        if it < n_burn:
            step = step * np.exp(0.2 * (acc - 0.8))[:, None, None]
        elif (it - n_burn) % thin == thin - 1:
            out.append(z.reshape(nx, C, J).copy())
        acc_hist.append(acc.mean())
    return np.concatenate(out, axis=1), float(np.mean(acc_hist[n_burn:])), step.ravel()


def estimate(m, X, rng, C=50, n_burn=300, thin=5, n_leap=10, n_keep=20, drop_nats=20.0, init="encoder"):
    S, acc, step = hmc_posterior(m, X, C, n_burn, n_keep, thin, n_leap, rng, init)   # (nx, n_keep*C, J)
    n_keep_s = S.shape[1] // C
    est = np.empty(len(X))
    n_drop = 0
    for i in range(len(X)):
        # screen trapped chains: a chain whose mean log joint is > drop_nats below the best chain sits in a
        # mode with < e^-drop_nats of the mass (ponytail: ignores mode volume, fine for a 3-D latent)
        Si = S[i].reshape(n_keep_s, C, -1)
        lj_c = m.log_joint(np.repeat(X[i:i + 1], n_keep_s * C, 0), Si.reshape(-1, Si.shape[-1])).reshape(n_keep_s, C).mean(0)
        good = lj_c > lj_c.max() - drop_nats
        n_drop += int((~good).sum())
        Sg = Si[:, good].reshape(-1, Si.shape[-1])
        half = len(Sg) // 2
        fit, ev = Sg[:half], Sg[half:]
        mu = fit.mean(0)
        cov = np.cov(fit.T) + 1e-6 * np.eye(m.n_z)
        L = np.linalg.cholesky(cov)
        d = np.linalg.solve(L, (ev - mu).T)
        logq = -0.5 * (d ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * m.n_z * np.log(2 * np.pi)
        lj = m.log_joint(np.repeat(X[i:i + 1], len(ev), 0), ev)
        est[i] = -logmeanexp(logq - lj)               # log p(x) = -log mean(q / joint)
    return est, acc, step, n_drop


def importance_estimate(m, X, rng, K=5000):
    out = np.empty(len(X))
    _, mu, lv = m.encode(X)
    for i in range(len(X)):
        sd = np.exp(0.5 * lv[i])
        z = mu[i] + sd * rng.normal(size=(K, m.n_z))
        logq = (-0.5 * ((z - mu[i]) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)).sum(1)
        lj = m.log_joint(np.repeat(X[i:i + 1], K, 0), z)
        out[i] = logmeanexp(lj - logq)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--deadline-min", type=float, default=100.0, help="whole-script budget; checked between chunks")
    ap.add_argument("--chunk", type=int, default=20, help="images per HMC batch")
    ap.add_argument("--smoke", action="store_true")
    ar = ap.parse_args()
    sfx = "_smoke" if ar.smoke else ""
    t0 = time.time()
    path = os.path.join(CKDIR, f"nz3_h100{sfx}.npz")
    if not os.path.exists(path):
        a = get_args(["--nz", "3", "--hidden", "100", "--epochs", str(ar.epochs), "--lr", "0.02",
                      "--deadline-sec", str(ar.deadline_min * 60 * 0.4), "--tag", "nz3_h100"] + (["--smoke"] if ar.smoke else []))
        train(a)
    m = load_model(f"nz3_h100{sfx}", 3, 100)
    _, _, Xte, _ = load_mnist()
    n = 8 if ar.smoke else ar.n_eval
    X = Xte[:n]
    rng = np.random.default_rng(0)
    kw = dict(n_burn=30, n_keep=4) if ar.smoke else {}
    ests, accs, steps, n_drop = [], [], [], 0
    for a0 in range(0, n, ar.chunk):                     # chunks so the deadline is checked inside the loop
        if ests and time.time() - t0 > ar.deadline_min * 60:
            print(f"DEADLINE: stopping after {a0} of {n} images", flush=True)
            break
        e_, ac_, st_, nd_ = estimate(m, X[a0:a0 + ar.chunk], rng, **kw)
        ests.append(e_); accs.append(ac_); steps.append(st_); n_drop += nd_
        print(f"chunk {a0}: mean logp {e_.mean():.2f} accept {ac_:.2f} elapsed {time.time() - t0:.0f}s", flush=True)
    est, acc, step = np.concatenate(ests), float(np.mean(accs)), np.concatenate(steps)
    n = len(est)
    X = X[:n]
    imp = importance_estimate(m, X, rng, K=500 if ar.smoke else 5000)
    ev = np.array([evaluate(m, X[i:i + 1], 7 + i, False)["elbo"] for i in range(n)])
    summ = dict(n=n, hmc_accept=acc, chains_dropped=n_drop, mean_step=float(step.mean()), mean_logpx_hmc=float(est.mean()),
                mean_logpx_importance=float(imp.mean()), mean_elbo=float(ev.mean()),
                mean_gap_hmc_minus_elbo=float((est - ev).mean()),
                mean_gap_imp_minus_elbo=float((imp - ev).mean()),
                mean_abs_hmc_minus_imp=float(np.abs(est - imp).mean()), sec=time.time() - t0)
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, hmc=est.tolist(), importance=imp.tolist(), elbo=ev.tolist()),
              open(os.path.join(LOGDIR, f"marginal_ll{sfx}.json"), "w"))
    import wandb
    try:
        run = wandb.init(project="papers-from-scratch", group="28_vae", name="marginal_ll" + sfx,
                         config=summ, reinit=True, settings=wandb.Settings(init_timeout=60))
    except Exception as e:  # noqa: BLE001
        print(f"WANDB ONLINE FAILED ({e}); OFFLINE")
        os.environ["WANDB_MODE"] = "offline"
        run = wandb.init(project="papers-from-scratch", group="28_vae", name="marginal_ll" + sfx,
                         config=summ, reinit=True)
    run.log({f"marg/{k}": v for k, v in summ.items()})
    run.log({"marg/hist_gap": wandb.Histogram(est - ev)})
    run.finish()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    lo, hi = min(ev.min(), est.min()) - 5, max(ev.max(), est.max()) + 5
    ax[0].scatter(ev, est, s=10, label="HMC estimator (App. D)")
    ax[0].scatter(ev, imp, s=10, marker="x", label="importance (encoder proposal)")
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1, label="y = ELBO")
    ax[0].set(xlabel="ELBO (nats)", ylabel="estimated log p(x) (nats)", title=f"Nz=3, {n} test images")
    ax[0].legend(fontsize=7)
    ax[1].hist(est - ev, bins=20, color="#1565C0")
    ax[1].set(xlabel="log p(x) estimate minus ELBO (nats)", title=f"gap, mean {np.mean(est - ev):.2f}; HMC accept {acc:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, f"marginal_ll{sfx}.png"), dpi=130)


if __name__ == "__main__":
    main()
