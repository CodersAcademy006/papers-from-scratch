"""
Section 6.2 rerun: Adam vs AdaGrad vs SGD+Nesterov on the 784-1000-1000-10
ReLU MLP with dropout, mean mini-batch gradients. Success bar: GitHub issue #114.

Stages: (1) learning-rate grid, seed 0; (2) chosen rate, seeds 1-3;
(3) bias-correction on/off (deterministic net, secondary). One CSV per run,
written epoch by epoch to logs/rerun/; summary.json holds the verdict.

    python3 run_experiment.py --smoke          # all code paths, tiny data
    python3 run_experiment.py --deadline-min 600
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")  # one BLAS thread per worker process

import argparse
import csv
import json
import resource
import time
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlp_relu import ReLUMLP
from mnist_data import load_mnist, one_hot
from optimizer import Adam, MomentumSGD, AdaGrad

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = [784, 1000, 1000, 10]
BATCH = 128
L2 = 1e-4
KEEP = (0.8, 0.5, 0.5)  # input, hidden, hidden
EVAL_N = 10000
GRID = {"adam": [1e-4, 3e-4, 1e-3, 3e-3],
        "adagrad": [1e-3, 3e-3, 1e-2, 3e-2],
        "nesterov": [0.01, 0.03, 0.1, 0.3]}
SEEDS = [1, 2, 3]
FIELDS = ["epoch", "train_cost", "train_ce", "train_l2", "clean_train_cost", "clean_train_err",
          "test_cost", "test_err", "best_test_err", "w0_norm", "w1_norm", "w2_norm",
          "g0_norm", "g1_norm", "g2_norm", "update_norm", "epoch_sec", "steps_per_sec",
          "rss_gb", "elapsed_min", "lr"]
DATA = {}


def init_worker(n_train, n_eval):
    X, y, Xt, yt = load_mnist()
    X, Xt = X.astype(np.float32), Xt.astype(np.float32)
    D = one_hot(y).astype(np.float32)
    Dt = one_hot(yt).astype(np.float32)
    DATA.update(X=X[:n_train], D=D[:n_train], Xt=Xt[:n_eval], Dt=Dt[:n_eval],
                Xe=X[:min(n_eval, n_train)], De=D[:min(n_eval, n_train)])


def make_opt(cfg, params):
    if cfg["opt"] == "adam":
        return Adam(params, alpha=cfg["lr"], beta2=cfg.get("beta2", 0.999),
                    bias_correction=cfg.get("bc", True))
    if cfg["opt"] == "adagrad":
        return AdaGrad(params, alpha=cfg["lr"])
    return MomentumSGD(params, lr=cfg["lr"], momentum=0.9, nesterov=True)


def evaluate(net, X, D):
    y = net.forward(X)[0][-1]
    return float(net.loss(y, D)), float(np.mean(y.argmax(1) != D.argmax(1)))


def run_one(cfg):
    X, D = DATA["X"], DATA["D"]
    net = ReLUMLP(ARCH, weight_std=0.01, l2=L2, seed=cfg["seed"])
    net.W = [w.astype(np.float32) for w in net.W]
    net.b = [b.astype(np.float32) for b in net.b]
    params = net.params()
    opt = make_opt(cfg, params)
    rng = np.random.default_rng(cfg["seed"])          # batch order, same for every optimizer
    drop = np.random.default_rng(cfg["seed"] + 1000)  # dropout masks, ditto
    n, best, t0 = X.shape[0], 1.0, time.time()
    status = "done"
    with open(cfg["path"], "w", newline="") as fh:
        out = csv.DictWriter(fh, FIELDS)
        out.writeheader()
        for epoch in range(cfg["epochs"]):
            if time.time() > cfg["end"]:
                status = "deadline"
                break
            te = time.time()
            perm = rng.permutation(n)
            w0 = net.W[0].copy()
            cost = l2_sum = 0.0
            steps = 0
            for start in range(0, n, BATCH):
                idx = perm[start:start + BATCH]
                masks = None
                if cfg["dropout"]:
                    masks = [(drop.random((len(idx), w), dtype=np.float32) < k).astype(np.float32) / np.float32(k)
                             for w, k in zip(ARCH[:-1], KEEP)]
                acts, pre = net.forward(X[idx], masks)
                Db = D[idx]
                l2 = 0.5 * L2 * sum(float(np.vdot(w, w)) for w in net.W)
                cost += float(net.loss(acts[-1], Db))
                l2_sum += l2
                grads = net.backward(acts, pre, Db, masks)
                opt.step(params, grads)
                steps += 1
            sec = time.time() - te
            cost /= steps
            l2_sum /= steps
            clean_cost, clean_err = evaluate(net, DATA["Xe"], DATA["De"])
            test_cost, test_err = evaluate(net, DATA["Xt"], DATA["Dt"])
            best = min(best, test_err)
            row = dict(epoch=epoch + 1, train_cost=cost, train_ce=cost - l2_sum, train_l2=l2_sum,
                       clean_train_cost=clean_cost, clean_train_err=clean_err, test_cost=test_cost,
                       test_err=test_err, best_test_err=best,
                       update_norm=float(np.linalg.norm(net.W[0] - w0)), epoch_sec=sec,
                       steps_per_sec=steps / sec, lr=cfg["lr"],
                       rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if os.uname().sysname == "Darwin" else 1e6),
                       elapsed_min=(time.time() - t0) / 60)
            for i in range(3):
                row[f"w{i}_norm"] = float(np.linalg.norm(net.W[i]))
                row[f"g{i}_norm"] = float(np.linalg.norm(grads[i]))
            out.writerow(row)
            fh.flush()
            if not np.isfinite(cost):
                status = "diverged"
                break
    cfg["status"] = status
    return cfg


def read(path):
    with open(path) as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def log_wandb(cfg):
    try:
        import wandb
        run = wandb.init(project="pfs-04-adam", name=os.path.basename(cfg["path"])[:-4],
                         group=cfg["stage"], reinit=True,
                         config={k: v for k, v in cfg.items() if k not in ("path", "end")},
                         settings=wandb.Settings(init_timeout=60))
        for row in read(cfg["path"]):
            run.log(row)
        run.finish()
    except Exception as e:  # logging only; the CSVs are the record
        print("wandb skipped:", type(e).__name__, e, flush=True)


def run_stage(pool, cfgs, wandb_on):
    for cfg in pool.imap_unordered(run_one, cfgs):
        rows = read(cfg["path"])
        last = rows[-1] if rows else {}
        print(f"{os.path.basename(cfg['path'])}: {cfg['status']} epochs={len(rows)} "
              f"train_cost={last.get('train_cost', float('nan')):.5f} test_err={last.get('test_err', float('nan')):.4f} "
              f"sec/epoch={last.get('epoch_sec', 0):.1f}", flush=True)
        if wandb_on:
            log_wandb(cfg)


def verdict(finals):
    """finals: {(opt, seed): rows}. Applies the bar written in issue #114."""
    E = min(len(r) for r in finals.values())
    res = {"common_epoch": E}
    if E == 0:
        return dict(res, verdict="INCONCLUSIVE")
    for opt in GRID:
        res[opt] = {
            "train_cost_last5_by_seed": [float(np.mean([r["train_cost"] for r in finals[opt, s][max(0, E - 5):E]])) for s in SEEDS],
            "test_err_by_seed": [finals[opt, s][E - 1]["test_err"] for s in SEEDS]}
    wins = {b: sum(a < c for a, c in zip(res["adam"]["train_cost_last5_by_seed"], res[b]["train_cost_last5_by_seed"]))
            for b in ("adagrad", "nesterov")}
    trained = all(e < 0.05 for opt in GRID for e in res[opt]["test_err_by_seed"])
    beaten = sum(w == len(SEEDS) for w in wins.values())
    if E < 50:
        v = "INCONCLUSIVE"
    elif not trained:
        v = "INVALID (an arm has test error >= 5%)"
    else:
        v = ["FAILED", "PARTIAL", "REPRODUCED"][beaten]
    return dict(res, adam_seed_wins=wins, all_arms_trained=trained, verdict=v)


def plot(figdir, groups, key, title, name):
    """groups: {label: [rows, ...]}; line = mean over runs, band = min..max."""
    plt.figure(figsize=(7, 5))
    for label, runs in groups.items():
        E = min(len(r) for r in runs)
        if not E:
            continue
        a = np.array([[r[key] for r in run[:E]] for run in runs])
        x = np.arange(1, E + 1)
        plt.plot(x, a.mean(0), label=label, marker="o" if E < 25 else None, markersize=3)
        plt.fill_between(x, a.min(0), a.max(0), alpha=0.2)
    plt.xlabel("epoch")
    plt.ylabel(key)
    plt.yscale("log")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, name), dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--deadline-min", type=float, default=600)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    start = time.time()
    end = start + a.deadline_min * 60
    sub = "smoke" if a.smoke else "rerun"
    logdir, figdir = os.path.join(HERE, "logs", sub), os.path.join(HERE, "figures", sub)
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    n_train, n_eval = (512, 256) if a.smoke else (60000, EVAL_N)
    grid_epochs, final_max, bias_epochs = (1, 1, 1) if a.smoke else (15, 100, 8)
    wandb_on = not a.smoke or os.environ.get("WANDB_MODE") == "offline"
    load_mnist()  # download once, before the workers race for it
    summary = {"arch": ARCH, "batch": BATCH, "l2": L2, "keep": KEEP, "smoke": a.smoke, "n_train": n_train}

    def save():
        summary["elapsed_min"] = (time.time() - start) / 60
        with open(os.path.join(logdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)

    def cfg(stage, name, opt, lr, seed, epochs, stop, dropout=True, **kw):
        return dict(stage=stage, path=os.path.join(logdir, name + ".csv"), opt=opt, lr=lr, seed=seed,
                    epochs=epochs, end=stop, dropout=dropout, **kw)

    with Pool(a.workers, initializer=init_worker, initargs=(n_train, n_eval)) as pool:
        # 1. grid (capped at a quarter of the deadline)
        grid = [cfg("grid", f"grid_{o}_lr{lr:g}", o, lr, 0, grid_epochs, start + 0.25 * (end - start))
                for o, lrs in GRID.items() for lr in lrs]
        run_stage(pool, grid, wandb_on)
        chosen, sec = {}, []
        summary["grid"] = {}
        for c in grid:
            rows = read(c["path"])
            sec += [r["epoch_sec"] for r in rows]
            score = float(np.mean([r["train_cost"] for r in rows[-2:]])) if len(rows) == grid_epochs else float("inf")
            score = score if np.isfinite(score) else float("inf")
            summary["grid"][f"{c['opt']}_{c['lr']:g}"] = {"score": score, "epochs": len(rows)}
            if score < chosen.get(c["opt"], (float("inf"), None))[0]:
                chosen[c["opt"]] = (score, c["lr"])
        assert len(chosen) == len(GRID), f"an optimizer has no finished grid run: {chosen}"
        summary["chosen_lr"] = {o: lr for o, (_, lr) in chosen.items()}
        summary["lr_at_grid_edge"] = {o: lr in (GRID[o][0], GRID[o][-1]) for o, lr in summary["chosen_lr"].items()}
        save()
        print("chosen", summary["chosen_lr"], flush=True)

        # 2. finals. Same epoch count for every run, sized from the measured grid speed.
        bias_reserve = min(60 * 60, 0.15 * (end - start))
        waves = int(np.ceil(len(GRID) * len(SEEDS) / a.workers))
        fit = int((end - bias_reserve - time.time()) / (waves * np.median(sec) * 1.15 + 1e-9))
        epochs = final_max if a.smoke else max(1, min(final_max, fit))
        summary["final_epochs_planned"] = epochs
        finals = [cfg("final", f"final_{o}_seed{s}", o, summary["chosen_lr"][o], s, epochs, end - bias_reserve)
                  for s in SEEDS for o in GRID]
        run_stage(pool, finals, wandb_on)
        rows = {(c["opt"], c["seed"]): read(c["path"]) for c in finals}
        summary["final"] = verdict(rows)
        save()
        print(json.dumps(summary["final"], indent=1), flush=True)
        for key, name in [("train_cost", "fig2a_dropout_train_cost.png"), ("test_err", "test_error.png")]:
            plot(figdir, {f"{o} lr={summary['chosen_lr'][o]:g}": [rows[o, s] for s in SEEDS] for o in GRID},
                 key, "MNIST 784-1000-1000-10, dropout, 3 seeds", name)
        plot(figdir, {f"{c['opt']} {c['lr']:g}": [read(c["path"])] for c in grid},
             "train_cost", "learning-rate grid, seed 0", "lr_grid.png")

        # 3. bias correction on/off
        bias = [cfg("bias", f"bias_b2{b2}_{'on' if bc else 'off'}_seed{s}", "adam", 1e-3, s, bias_epochs, end,
                    dropout=False, beta2=b2, bc=bc)
                for s in SEEDS for b2 in (0.999, 0.9999) for bc in (True, False)]
        run_stage(pool, bias, wandb_on)
        groups, summary["bias"] = {}, {}
        for c in bias:
            r = read(c["path"])
            label = f"beta2={c['beta2']} {'with' if c['bc'] else 'without'} correction"
            groups.setdefault(label, []).append(r)
            summary["bias"].setdefault(label, []).append(
                {"seed": c["seed"], "epochs": len(r), "train_cost": r[-1]["train_cost"] if r else None})
        plot(figdir, groups, "train_cost", "bias correction, deterministic MLP, alpha=0.001", "bias_correction.png")
        save()
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
