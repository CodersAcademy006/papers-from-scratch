"""
Train + measure everything on real MNIST. Usage:
  python run_experiments.py --smoke                       tiny real-data pass over every code path (prefix smoke_)
  python run_experiments.py --epochs 6 --seeds 1 --tag local
Per (config, seed) it writes logs/<tag>_<config>_s<seed>.json; then logs/<tag>_summary.{json,md} and figures/<tag>_*.png.
wandb: project papers-from-scratch, group 44_neural_ode (offline if WANDB_MODE=offline or login missing).
"""
import argparse, json, os, time, tracemalloc, warnings
import numpy as np
from mnist_data import load_mnist
from model import Net, Adam, pool
from odeint import Field, solve, adjoint_grad, backprop_grad

# numpy 2.1 + macOS Accelerate emits bogus 'divide by zero / overflow / invalid in matmul' on plain finite matmuls
# (checked: a@b equals einsum bit for bit, all finite). Only this exact message is filtered; real NaNs still surface in the loss.
warnings.filterwarnings("ignore", message=".*encountered in matmul")
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS, FIGS = os.path.join(HERE, "logs"), os.path.join(HERE, "figures")
# name: (mode, solver, K)
CONFIGS = {
    "resnet6": ("resnet", "euler", 6),
    "rknet_rk4_K2": ("backprop", "rk4", 2),
    "odenet_rk4_K2": ("adjoint", "rk4", 2),
    "rknet_euler_K6": ("backprop", "euler", 6),
    "odenet_euler_K6": ("adjoint", "euler", 6),
}
TEST_KS = [1, 2, 3, 4, 6, 8, 16]
AGREE_KS = [1, 2, 4, 8, 16, 32, 64]


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def init_wandb(name, cfg):
    try:
        import wandb
        run = wandb.init(project="papers-from-scratch", group="44_neural_ode", name=name, config=cfg,
                         settings=wandb.Settings(init_timeout=45))
        return wandb, run
    except Exception as e:  # wandb must never kill the run
        log(f"wandb unavailable ({e!r}); continuing without")
        return None, None


def agreement(net, X, y, ks=AGREE_KS, with_ref=True):
    """adjoint vs exact backprop on the current params and batch, for both solvers, plus a K=512 RK4 backprop reference."""
    net.mode = "backprop"; net.solver = "rk4"
    z0 = np.maximum(X @ net.Ws + net.bs, 0.0)
    th = net.th[0]
    # dL/dz1 from head: recompute with exact RK4 K=64 endpoint, fixed for all comparisons (same a1 shape for every K)
    def a1_of(z1):
        lg = z1 @ net.Wh + net.bh; m = lg - lg.max(1, keepdims=True)
        p = np.exp(m); p /= p.sum(1, keepdims=True); p[np.arange(len(y)), y] -= 1.0
        return p / len(y) @ net.Wh.T
    ref = None
    out = {"K": ks}
    if with_ref:
        z1r, tr = solve(net.F, th, z0, 0, 1, 512, "rk4", keep=True)
        ref = backprop_grad(net.F, th, tr, a1_of(z1r), 0, 1, 512, "rk4")[1]
    for solver in ["euler", "rk4"]:
        e_bp, e_ref, e_bpref = [], [], []
        for K in ks:
            z1, traj = solve(net.F, th, z0, 0, 1, K, solver, keep=True)
            a1 = a1_of(z1)
            gb = backprop_grad(net.F, th, traj, a1, 0, 1, K, solver)[1]
            ga = adjoint_grad(net.F, th, z1, a1, 0, 1, K, solver)[2]
            e_bp.append(rel(ga, gb))
            if with_ref: e_ref.append(rel(ga, ref)); e_bpref.append(rel(gb, ref))
        out[solver] = {"adj_vs_backprop": e_bp, "adj_vs_ref": e_ref, "backprop_vs_ref": e_bpref}
    return out


def mem_sweep(Ks, B=128, D=64, H=64):
    """peak python/numpy allocation (tracemalloc) of one gradient computation vs number of steps, RK4."""
    rng = np.random.default_rng(0); F = Field(D, H); th = F.init(rng); z0 = rng.standard_normal((B, D)); a1 = rng.standard_normal((B, D))
    res = {"K": Ks, "adjoint_peak_MB": [], "backprop_peak_MB": [], "adjoint_floats": [], "backprop_floats": []}
    for K in Ks:
        for key, fn in [("adjoint", lambda: adjoint_grad(F, th, solve(F, th, z0, 0, 1, K, "rk4"), a1, 0, 1, K, "rk4")),
                        ("backprop", lambda: backprop_grad(F, th, solve(F, th, z0, 0, 1, K, "rk4", keep=True)[1], a1, 0, 1, K, "rk4"))]:
            tracemalloc.start(); fn(); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
            res[f"{key}_peak_MB"].append(peak / 2 ** 20)
        res["adjoint_floats"].append(B * D); res["backprop_floats"].append((K + 1) * B * D)
    return res


def train(name, cfgname, seed, data, a, deadline):
    mode, solver, K = CONFIGS[cfgname]
    Xtr, ytr, Xte, yte = data
    net = Net(mode, solver, K, seed=seed)
    cfg = dict(config=cfgname, mode=mode, solver=solver, K=K, seed=seed, epochs=a.epochs, bs=a.bs, lr=a.lr, n_train=len(Xtr),
               n_params=net.n_params(), n_ode_params=net.n_ode_params())
    wb, run = init_wandb(name, cfg)
    wlog = (lambda d, step=None: wb.log(d, step=step)) if run else (lambda d, step=None: None)
    opt = Adam(net.params, lr=a.lr)
    rng = np.random.default_rng(1000 + seed)
    spe = len(Xtr) // a.bs; total = spe * a.epochs; step = 0
    stored = fwd_nfe = bwd_nfe = 0
    hist = []; t_start = time.time(); stopped = False; compute_s = 0.0
    wlog({"params/total": cfg["n_params"], "params/ode": cfg["n_ode_params"]}, step=0)
    for ep in range(a.epochs):
        perm = rng.permutation(len(Xtr)); t_ep = time.time(); Ls, As = [], []
        for i in range(spe):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            lr = a.lr * 0.5 * (1 + np.cos(np.pi * step / total))
            t0 = time.time()
            loss, acc, grads = net.loss_grads(Xtr[idx], ytr[idx])
            opt.step(grads, lr)
            dt = time.time() - t0; step += 1; compute_s += dt; stored, fwd_nfe, bwd_nfe = net.stored_floats, net.last_fwd_nfe, net.last_bwd_nfe; Ls.append(loss); As.append(acc)
            if step % a.log_every == 0 or step == 1:
                gn = float(np.sqrt(sum((g ** 2).sum() for g in grads))); gno = float(np.sqrt(sum((g ** 2).sum() for g in grads[2:2 + len(net.th)])))
                d = {"train/loss": loss, "train/acc": acc, "train/nfe_fwd": net.last_fwd_nfe, "train/nfe_bwd": net.last_bwd_nfe,
                     "train/grad_norm": gn, "train/grad_norm_ode": gno, "train/step_ms": dt * 1e3, "train/img_per_s": a.bs / dt,
                     "train/lr": lr, "train/z0_norm": float(np.linalg.norm(net.z0, axis=1).mean()),
                     "train/z1_norm": float(np.linalg.norm(net.z1, axis=1).mean()),
                     "train/dz_norm": float(np.linalg.norm(net.z1 - net.z0, axis=1).mean()), "mem/stored_floats": net.stored_floats}
                if mode == "adjoint" and step % (a.log_every * 5) == 0:  # live adjoint-vs-backprop agreement on this batch
                    d["train/agree_adj_vs_bp"] = agreement(net, Xtr[idx], ytr[idx], ks=[K], with_ref=False)[solver]["adj_vs_backprop"][0]
                    net.mode, net.solver = mode, solver
                wlog(d, step=step)
            if time.time() > deadline:
                stopped = True; break
        tl, ta, nfe = net.evaluate(Xte, yte)
        rec = {"epoch": ep + 1, "train_loss": float(np.mean(Ls)), "train_acc": float(np.mean(As)), "test_loss": tl, "test_acc": ta,
               "test_nfe_per_batch": nfe, "epoch_s": time.time() - t_ep}
        hist.append(rec)
        log(f"{name} ep{ep + 1}/{a.epochs} loss {rec['train_loss']:.4f} train {rec['train_acc']:.4f} test {ta:.4f} ({rec['epoch_s']:.0f}s)")
        w = {"test/loss": tl, "test/acc": ta, "test/nfe_fwd": nfe, "epoch/train_loss": rec["train_loss"], "epoch/train_acc": rec["train_acc"],
             "epoch/time_s": rec["epoch_s"], "epoch": ep + 1}
        if run:
            w["hist/z1"] = wb.Histogram(net.z1.ravel()); w["hist/theta"] = wb.Histogram(np.concatenate([t.ravel() for t in net.th]))
        wlog(w, step=step)
        if stopped:
            log(f"{name}: deadline hit, stopping early"); break
    res = {"name": name, **cfg, "final_test_acc": hist[-1]["test_acc"], "history": hist, "train_time_s": compute_s, "wall_s": time.time() - t_start,
           "stopped_early": stopped, "stored_floats_per_batch": stored, "fwd_nfe": fwd_nfe, "bwd_evals": bwd_nfe}
    if mode != "resnet":  # test-time step-count sweep (paper Fig 3a analogue) + gradient agreement on the trained params
        ksw = {}
        for k in TEST_KS:
            _, acc_k, nfe_k = net.evaluate(Xte, yte, K=k); ksw[k] = {"acc": acc_k, "nfe": nfe_k}
        res["test_K_sweep"] = ksw
        if mode == "adjoint":
            res["agreement"] = agreement(net, Xte[:256], yte[:256])
        if run:
            wlog({"tbl/test_K_sweep": wb.Table(columns=["K", "acc", "nfe"], data=[[k, v["acc"], v["nfe"]] for k, v in ksw.items()])})
    wlog({"final/test_acc": res["final_test_acc"], "final/train_compute_s": res["train_time_s"]})
    if run:
        for k, v in res.get("test_K_sweep", {}).items(): run.summary[f"final/K{k}_acc"] = v["acc"]
        run.finish()
    return res


def summarize(tag, results, mem):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    by = {}
    for r in results: by.setdefault(r["config"], []).append(r)
    rows = ["| model | solver/K | grad method | test acc % (mean +- std, n seeds) | params | ODE/block params | NFE fwd | evals bwd | floats stored/batch | train compute s |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for c, rs in by.items():
        acc = np.array([r["final_test_acc"] for r in rs]) * 100
        rows.append(f"| {c} | {rs[0]['solver']}/{rs[0]['K']} | {rs[0]['mode']} | {acc.mean():.2f} +- {acc.std():.2f} (n={len(rs)}) | {rs[0]['n_params']} | "
                    f"{rs[0]['n_ode_params']} | {rs[0]['fwd_nfe']} | {rs[0]['bwd_evals']} | {rs[0]['stored_floats_per_batch']} | {np.mean([r['train_time_s'] for r in rs]):.0f} |")
    open(os.path.join(LOGS, f"{tag}_summary.md"), "w").write("\n".join(rows) + "\n")
    json.dump({"results": {c: [r["final_test_acc"] for r in rs] for c, rs in by.items()}, "mem": mem}, open(os.path.join(LOGS, f"{tag}_summary.json"), "w"), indent=1)
    print("\n".join(rows))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c, rs in by.items():
        h = rs[0]["history"]; ax[0].plot([x["epoch"] for x in h], [x["test_acc"] * 100 for x in h], "o-", label=c)
        if "test_K_sweep" in rs[0]:
            ks = list(rs[0]["test_K_sweep"].keys()); ax[1].plot([int(k) for k in ks], [np.mean([r["test_K_sweep"][k]["acc"] for r in rs]) * 100 for k in ks], "o-", label=c)
    ax[0].set(xlabel="epoch", ylabel="test acc %", title="test accuracy"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel="solver steps K at test time", ylabel="test acc %", title="test-time step count (trained at fixed K)", xscale="log"); ax[1].legend(fontsize=7)
    names = list(by); ax[2].bar(range(len(names)), [by[c][0]["fwd_nfe"] for c in names], width=.4, label="forward f evals")
    ax[2].bar(np.arange(len(names)) + .4, [by[c][0]["bwd_evals"] for c in names], width=.4, label="backward f + vjp evals")
    ax[2].set_xticks(np.arange(len(names)) + .2); ax[2].set_xticklabels(names, rotation=20, fontsize=7); ax[2].set_title("NFE per batch"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, f"{tag}_accuracy_nfe.png"), dpi=110); plt.close()
    ag = next((r["agreement"] for r in results if "agreement" in r), None)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if ag:
        hh = 1.0 / np.array(ag["K"])
        for s, c in [("euler", "C0"), ("rk4", "C1")]:
            ax[0].loglog(hh, ag[s]["adj_vs_backprop"], "o-", c=c, label=f"{s}: adjoint vs backprop-thru-solver")
            ax[0].loglog(hh, ag[s]["adj_vs_ref"], "x--", c=c, alpha=.6, label=f"{s}: adjoint vs RK4 K=512 reference")
        ax[0].set(xlabel="step size h = 1/K", ylabel="relative error of dL/dtheta", title="gradient agreement, trained MNIST params"); ax[0].legend(fontsize=7)
    ax[1].plot(mem["K"], mem["adjoint_peak_MB"], "o-", label="adjoint"); ax[1].plot(mem["K"], mem["backprop_peak_MB"], "s-", label="backprop through solver")
    ax[1].set(xlabel="solver steps K (depth)", ylabel="peak allocation MB (tracemalloc)", title="memory vs depth (RK4, B=128, D=64)", xscale="log"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, f"{tag}_agreement_memory.png"), dpi=110); plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true"); p.add_argument("--epochs", type=int, default=6); p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--seed0", type=int, default=0); p.add_argument("--tag", default="local"); p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--n_train", type=int, default=60000); p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--deadline-min", type=float, default=1e9); p.add_argument("--configs", default=",".join(CONFIGS))
    a = p.parse_args()
    if a.smoke:
        a.epochs, a.seeds, a.n_train, a.tag, a.log_every = 1, 1, 3000, "smoke", 5
    os.makedirs(LOGS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    deadline = time.time() + a.deadline_min * 60
    Xtr, ytr, Xte, yte = load_mnist()
    Xtr, ytr = pool(Xtr[:a.n_train]), ytr[:a.n_train]; Xte, yte = pool(Xte[:1000] if a.smoke else Xte), (yte[:1000] if a.smoke else yte)
    log(f"MNIST real data: train {Xtr.shape} test {Xte.shape}, pixel range {Xtr.min():.2f}-{Xtr.max():.2f}")
    results = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        for c in a.configs.split(","):
            if time.time() > deadline: log("deadline: skipping remaining runs"); break
            r = train(f"{a.tag}-{c}-s{seed}", c, seed, (Xtr, ytr, Xte, yte), a, deadline)
            json.dump(r, open(os.path.join(LOGS, f"{a.tag}_{c}_s{seed}.json"), "w"), indent=1); results.append(r)
    mem = mem_sweep([2, 8, 32] if a.smoke else [2, 4, 8, 16, 32, 64, 128, 256, 512])
    summarize(a.tag, results, mem)
    log("done")


if __name__ == "__main__":
    main()
