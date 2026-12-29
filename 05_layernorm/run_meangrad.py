"""Mean-gradient rerun of the feed-forward LN/BN comparison: full 60k, 3 seeds, batch 4/16/128, SGD lr 0.1.
NormMLP's gradients are of the summed loss, so the step is lr/B (identical to mean-gradient SGD). float32.
One csv per run in logs/meangrad/, written every epoch; finished runs are skipped on restart.
  python run_meangrad.py --smoke | python run_meangrad.py --procs 4 --deadline-min 180"""
import argparse, itertools, os, time
from multiprocessing import Pool
import numpy as np
from mlp_norm import NormMLP
from mnist_data import load_mnist, one_hot

ARCH = [784, 1000, 1000, 10]
MODES = ["none", "batchnorm", "layernorm"]
DATA = None


def data():
    global DATA
    if DATA is None:
        X, y, Xt, yt = load_mnist()
        DATA = X.astype(np.float32), one_hot(y).astype(np.float32), Xt.astype(np.float32), yt
    return DATA


def make_net(mode, seed):
    net = NormMLP(ARCH, norm_mode=mode, weight_std=0.01, seed=seed)
    net.W = [w.astype(np.float32) for w in net.W]
    net.b = [None if b is None else b.astype(np.float32) for b in net.b]
    for n in net.norm:
        if n is not None:
            n.gamma, n.beta = n.gamma.astype(np.float32), n.beta.astype(np.float32)
    return net


def job(a):
    mode, bs, seed, epochs, lr, n_train, out, deadline = a
    path = f"{out}/{mode}_bz{bs}_s{seed}.csv"
    if os.path.exists(path) and len(open(path).readlines()) == epochs + 1:
        return f"{path} cached"
    X, D, Xt, yt = data()
    X, D = X[:n_train], D[:n_train]
    net, rng = make_net(mode, seed), np.random.default_rng(seed)
    t0 = time.time()
    with open(path, "w") as log:
        log.write("epoch,train_nll,test_err,sec\n")
        for epoch in range(epochs):
            perm = rng.permutation(len(X))
            total = 0.0
            for start in range(0, len(X), bs):
                if time.time() > deadline:
                    return f"{path} STOPPED at deadline, epoch {epoch}"
                idx = perm[start:start + bs]
                act, caches = net.forward_train(X[idx])
                total += float(net.loss(act[-1], D[idx]))
                net.step(*net.backward(act, caches, D[idx]), lr / len(idx))
            err = np.mean(np.concatenate([net.forward_eval(Xt[i:i + 1000]).argmax(1) for i in range(0, len(Xt), 1000)]) != yt)
            log.write(f"{epoch},{total / len(X):.6f},{err:.6f},{time.time() - t0:.1f}\n"); log.flush()
    return f"{path} done err={err:.4f} {time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batches", type=int, nargs="+", default=[128, 16, 4]); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--deadline-min", type=float, default=180); ap.add_argument("--out", default="logs/meangrad")
    a = ap.parse_args()
    n_train = 60000
    if a.smoke:
        a.epochs, n_train, a.out = 2, 512, a.out + "_smoke"
    os.makedirs(a.out, exist_ok=True)
    data()
    deadline = time.time() + 60 * a.deadline_min
    jobs = [(m, b, s, a.epochs, a.lr, n_train, a.out, deadline)
            for s, b, m in itertools.product(range(a.seeds), a.batches, MODES)]
    with Pool(a.procs) as p:
        for r in p.imap_unordered(job, jobs):
            print(r, flush=True)
