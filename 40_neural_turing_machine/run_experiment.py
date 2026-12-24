"""Train NTM (LSTM controller), NTM (feedforward controller) and plain LSTM on copy / repeat copy / associative recall with
short sequences, then test on much longer ones (length generalisation).
  python run_experiment.py --tasks copy --models ntm_lstm ntm_ff lstm --seeds 1 --iters 3000 --tag local
  python run_experiment.py --smoke                      (every code path, tiny sizes)
wandb: project papers-from-scratch, group 40_neural_turing_machine, offline unless WANDB_MODE says otherwise."""
import argparse, itertools, json, os, time
from multiprocessing import Pool
import numpy as np
from ntm import NTM, Adam
from tasks import TASKS, sample

os.environ.setdefault("WANDB_MODE", "offline")
# train sizes (sampled uniformly per batch) and test sizes. copy: T; repeat: (T,R); assoc: number of items.
CFG = {
    "copy":   dict(train=lambda r, mx: int(r.integers(1, mx + 1)), tmax=10, test=[5, 10, 15, 20, 30, 40, 60, 80, 100]),
    "repeat": dict(train=lambda r, mx: (int(r.integers(1, mx + 1)), int(r.integers(1, mx + 1))), tmax=4, test=[(2, 2), (4, 4), (6, 4), (4, 6), (6, 6), (8, 8), (10, 10)]),
    "assoc":  dict(train=lambda r, mx: int(r.integers(2, mx + 1)), tmax=6, test=[2, 4, 6, 8, 10, 14, 20]),
}


def make_model(kind, task, seed, H, N, M):
    d = TASKS[task]
    if kind == "ntm_lstm": return NTM(d["dx"], d["dy"], "lstm", True, H, N, M, seed)
    if kind == "ntm_ff": return NTM(d["dx"], d["dy"], "ff", True, H, N, M, seed)
    target = NTM(d["dx"], d["dy"], "lstm", True, H, N, M, seed).n_params()
    if kind == "lstm":   # parameter-matched to the NTM-LSTM
        h = min(range(8, 600), key=lambda h: abs(NTM(d["dx"], d["dy"], "lstm", False, h, N, M, seed).n_params() - target))
    else: h = 256        # lstm256: bigger baseline
    return NTM(d["dx"], d["dy"], "lstm", False, h, N, M, seed)


def evaluate(net, task, size, rng, B=32):
    X, Y, m = sample(task, rng, B, size)
    Z = net.forward(X)
    pr = 1 / (1 + np.exp(-Z))
    err = (((pr > 0.5) != (Y > 0.5)) * m[:, :, None]).sum(axis=(0, 2))       # bit errors per sequence (B,)
    nll = float((m[:, :, None] * (np.logaddexp(0, Z) - Y * Z)).sum() / B)
    return dict(bit_err=float(err.mean()), seq_acc=float((err == 0).mean()), nats=nll, steps=int(X.shape[0])), (X, Y, m, pr)


def job(a):
    task, kind, seed, iters, B, lr, tag, use_wandb, deadline, H, N, M, tmax = a
    name = f"{tag}_{task}_{kind}_s{seed}"
    if deadline is not None and time.time() > deadline: return f"{name} SKIPPED (deadline)"
    c = CFG[task]; rng = np.random.default_rng(1000 + seed); tmax = tmax or c["tmax"]
    net = make_model(kind, task, seed, H, N, M); opt = Adam(net.p, lr=lr)
    run = None
    if use_wandb:
        import wandb
        run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="40_neural_turing_machine", name=name,
                         config=dict(task=task, model=kind, seed=seed, iters=iters, batch=B, lr=lr, params=net.n_params(), H=net.H, N=N, M=M, train_max=tmax),
                         reinit="finish_previous", settings=wandb.Settings(silent=True, console="off"))
    hist = []; t0 = time.time(); step_t = 0.0; ema_err = None; done = 0
    log_every = max(1, iters // 100)
    groups = {"ctrl": ["Wc", "bc"], "heads": ["Wp", "bp"], "out": ["Wo", "bo"]}
    for it in range(1, iters + 1):
        if deadline is not None and time.time() > deadline: break
        size = c["train"](rng, tmax)
        X, Y, m = sample(task, rng, B, size)
        ts = time.time()
        L, G, Z = net.loss_grads(X, Y, m)
        gn = opt.step(G)
        dt = time.time() - ts; step_t += dt; done = it
        err = float((((Z > 0) != (Y > 0.5)) * m[:, :, None]).sum() / B)
        ema_err = err if ema_err is None else 0.98 * ema_err + 0.02 * err
        if it % log_every == 0 or it == iters:
            row = dict(iter=it, loss_nats=L, bit_err=err, bit_err_ema=ema_err, grad_norm=gn, seq_steps=int(X.shape[0]), step_ms=1000 * dt,
                       steps_per_sec=X.shape[0] * B / max(dt, 1e-9), wall=time.time() - t0, lr=lr,
                       weight_norm=float(np.sqrt(sum((v ** 2).sum() for v in net.p.values()))), loss_bits_per_step=L / np.log(2) / X.shape[0])
            for g, ks in groups.items():
                row[f"gnorm_{g}"] = float(np.sqrt(sum((G[k] ** 2).sum() for k in ks if k in G)))
                row[f"wnorm_{g}"] = float(np.sqrt(sum((net.p[k] ** 2).sum() for k in ks if k in net.p)))
            row.update(net.head_stats())
            if it % (log_every * 10) == 0 or it == iters:   # periodic eval at the largest training size and a 2x one (generalisation during training)
                for nm, sz in (("evtrain", tmax if task != "repeat" else (tmax, tmax)), ("ev2x", 2 * tmax if task != "repeat" else (2 * tmax, 2 * tmax))):
                    r_, _ = evaluate(net, task, sz, np.random.default_rng(7)); row[f"{nm}_bit_err"] = r_["bit_err"]; row[f"{nm}_seq_acc"] = r_["seq_acc"]
            hist.append(row)
            if run:
                run.log({k: v for k, v in row.items() if k != "iter"}, step=it)
                if it % (log_every * 10) == 0:
                    import wandb
                    run.log({"hist_Wo": wandb.Histogram(net.p["Wo"].ravel()), "hist_Wc": wandb.Histogram(net.p["Wc"].ravel())}, step=it)
            if it % (log_every * 10) == 0 or it == iters:
                print(f"{name} it {it}/{iters} nats {L:.2f} bit_err {err:.2f} (ema {ema_err:.2f}) gn {gn:.2f} {1000 * dt:.0f} ms/step-batch", flush=True)
    # final generalisation sweep + a qualitative dump (weights per step for batch element 0) at train max and the longest test size
    gen = {}
    for sz in c["test"]:
        if deadline is not None and time.time() > deadline + 300: break   # eval gets 5 min of grace
        r_, _ = evaluate(net, task, sz, np.random.default_rng(99)); gen[str(sz)] = r_
        if run: run.log({f"gen_{str(sz).replace(' ', '')}_bit_err": r_["bit_err"], f"gen_{str(sz).replace(' ', '')}_seq_acc": r_["seq_acc"]})
    dump = {}
    for tag_, sz in (("train", c["test"][1] if task != "assoc" else 4), ("long", c["test"][-2])):
        _, (X, Y, m, pr) = evaluate(net, task, sz, np.random.default_rng(5), B=4)
        dump[f"{tag_}_X"], dump[f"{tag_}_Y"], dump[f"{tag_}_m"], dump[f"{tag_}_pred"] = X[:, 0], Y[:, 0], m[:, 0], pr[:, 0]
        if net.mem:
            dump[f"{tag_}_ww"] = np.stack([s["ww"][0] for s in net.steps]); dump[f"{tag_}_wr"] = np.stack([s["wr"][0] for s in net.steps])
    np.savez_compressed(f"logs/{name}_sample.npz", **dump)
    wall = time.time() - t0
    out = dict(name=name, task=task, model=kind, seed=seed, iters_done=done, iters=iters, params=net.n_params(), H=net.H, batch=B, lr=lr, train_max=tmax,
               wall_sec=wall, sec_per_iter=step_t / max(done, 1), hist=hist, gen=gen, wandb=bool(run))
    json.dump(out, open(f"logs/{name}.json", "w"))
    if run:
        run.summary["wall_sec"] = wall; run.summary["params"] = net.n_params(); run.finish()
    line = f"{name} iters {done}/{iters} params {net.n_params()} wall {wall:.0f}s gen " + " ".join(f"{k}:{v['bit_err']:.1f}" for k, v in gen.items())
    print(line, flush=True); return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["copy", "repeat", "assoc"]); ap.add_argument("--models", nargs="+", default=["ntm_lstm", "ntm_ff", "lstm"])
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3000); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--H", type=int, default=100); ap.add_argument("--N", type=int, default=128); ap.add_argument("--M", type=int, default=20)
    ap.add_argument("--tmax", type=int, default=None, help="max training length parameter (default per task)")
    ap.add_argument("--procs", type=int, default=1); ap.add_argument("--tag", default="local"); ap.add_argument("--deadline-min", type=float, default=None)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no-figures", action="store_true"); ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    t0 = time.time(); deadline = t0 + a.deadline_min * 60 if a.deadline_min else None
    os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
    if a.smoke:
        a.tag, a.iters, a.seeds, a.H, a.N, a.M, a.batch, a.tmax = "smoke", 20, 1, 16, 16, 8, 4, 2
        CFG["copy"]["test"] = [2, 4, 6]; CFG["repeat"]["test"] = [(1, 1), (2, 2), (3, 3)]; CFG["assoc"]["test"] = [2, 3, 4]
    jobs = [(t, m, s, a.iters, a.batch, a.lr, a.tag, not a.no_wandb, deadline, a.H, a.N, a.M, a.tmax)
            for s, t, m in itertools.product(range(a.seed0, a.seed0 + a.seeds), a.tasks, a.models)]
    print(f"{len(jobs)} jobs, procs={a.procs}", flush=True)
    if a.procs > 1:
        with Pool(a.procs) as p: lines = list(p.imap(job, jobs))
    else: lines = [job(j) for j in jobs]
    open(f"logs/{a.tag}_summary.log", "w").write("\n".join(lines) + "\n")
    if not a.no_figures:
        import figures; figures.make_all(a.tag)
    print("done in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
