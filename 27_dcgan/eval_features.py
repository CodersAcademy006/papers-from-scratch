"""Are the discriminator's features useful for classification (DCGAN Sec 5.1)? Linear L2-SVM on 1000 MNIST labels over
(a) features of the trained D, (b) features of random-init D's of the same shape, (c) raw pixels. Same draws, same C search.
Features: every D conv layer after LeakyReLU, max-pooled to 4x4, flattened, concatenated.
The saved npz has no BN running stats, so they are re-estimated from unlabelled train images, identically for every D.
usage: python eval_features.py --out DIR [--smoke] [--wandb]"""
import argparse, json, resource, signal, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from dcgan import build_D, build_G
from layers import BN
from mnist_data import load_mnist

H = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--params", default=str(H / "logs_kaggle/params_kaggle.npz")); ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--deadline", type=float, default=90, help="minutes, whole run")
a = ap.parse_args()
S = a.smoke
N_CALIB, PER_CLASS, N_TEST, N_DRAWS, RAND_SEEDS = (256, 5, 200, 2, [0, 1]) if S else (10000, 100, 10000, 10, [0, 1, 2])
CS = [1e-4, 1e-2] if S else [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
C_WIDTH, D_WIDTH = 64, 32   # the committed weights; train.py defaults are 128/64
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
res = {"config": dict(smoke=S, n_calib=N_CALIB, labels_per_class=PER_CLASS, n_test=N_TEST, draws=N_DRAWS,
                      random_seeds=RAND_SEEDS, Cs=CS, c=C_WIDTH, d=D_WIDTH), "fits": [], "stages": {}}


def save():
    res["elapsed_s"] = time.time() - t0
    (out / "results.tmp").write_text(json.dumps(res, indent=1)); (out / "results.tmp").replace(out / "results.json")


def _alarm(*_): raise TimeoutError("stage or run deadline exceeded")


signal.signal(signal.SIGALRM, _alarm)


@contextmanager
def stage(name, limit_s):
    left = a.deadline * 60 - (time.time() - t0)
    if left < 1: raise TimeoutError(f"run deadline before {name}")
    t = time.time(); signal.alarm(int(max(1, min(limit_s, left))))
    try: yield
    finally: signal.alarm(0); res["stages"][name] = time.time() - t; print(f"[{name}] {time.time() - t:.1f}s", flush=True); save()


run = None
if a.wandb:
    import wandb
    run = wandb.init(project="papers-from-scratch", group="27_dcgan", name="dcgan-features" + ("-smoke" if S else ""),
                     config=res["config"], mode="offline", dir=str(out))

with stage("load", 600):
    Xtr, ytr, Xte, yte = load_mnist()
    Xtr, Xte = Xtr.reshape(-1, 28, 28).astype(np.float32), Xte.reshape(-1, 28, 28).astype(np.float32)[:N_TEST]; yte = yte[:N_TEST]
    assert 0.9 < Xtr.max() <= 1.0, "expected pixels in [0,1]"
    pad = lambda X: np.pad(X * 2 - 1, ((0, 0), (2, 2), (2, 2)), constant_values=-1)[:, None]   # as in train.py
    draws = []
    for s in range(N_DRAWS):     # disjoint train / validation labels per draw
        rng = np.random.default_rng(1000 + s)
        idx = [rng.choice(np.flatnonzero(ytr == k), 2 * PER_CLASS, replace=False) for k in range(10)]
        draws.append((np.concatenate([i[:PER_CLASS] for i in idx]), np.concatenate([i[PER_CLASS:] for i in idx])))
    pool = np.unique(np.concatenate([np.concatenate(d) for d in draws]))
    Xp, Xt = pad(Xtr[pool]), pad(Xte)
    calib = pad(Xtr[np.random.default_rng(7).choice(len(Xtr), N_CALIB, replace=False)])


def load_trained():
    D = build_D(np.random.default_rng(0), D_WIDTH)
    z = np.load(a.params)
    for n, p, _, _ in D.params():
        assert z["D" + n].shape == p.shape, (n, z["D" + n].shape, p.shape); p[...] = z["D" + n]
    assert len([k for k in z.files if k.startswith("D")]) == len(D.params())
    return D


def random_D(seed):
    rng = np.random.default_rng(seed); build_G(rng, 100, C_WIDTH)   # same RNG order as train.py: seed 0 = the trained D's own init
    return build_D(rng, D_WIDTH)


def calibrate(D):
    """BN running stats = plain average of batch stats over the calibration images."""
    bns = [l for l in D.layers if isinstance(l, BN)]
    for k in range(len(calib) // 128):
        for l in bns: l.mom = 1 / (k + 1)
        D.forward(calib[k * 128:(k + 1) * 128], train=True)


def features(D, X):
    chunks = []
    for i in range(0, len(X), 250):
        x, f = X[i:i + 250], []
        for l in D.layers[:8]:
            x = l.forward(x, train=False)
            if getattr(l, "kind", None) == "lrelu":
                n, c, h, _ = x.shape; f.append(x.reshape(n, c, 4, h // 4, 4, h // 4).max((3, 5)).reshape(n, -1))
        chunks.append(np.concatenate(f, 1))
    return np.concatenate(chunks)


def fit_svm(X, y, C):
    """one-vs-all linear L2-SVM: 0.5|W|^2 + C sum max(0, 1 - y_k f_k)^2, all 10 columns in one L-BFGS run."""
    n, d = X.shape; Y = 2.0 * np.eye(10)[y] - 1

    def obj(w):
        W, b = w[:d * 10].reshape(d, 10), w[d * 10:]
        m = np.maximum(0, 1 - Y * (X @ W + b)); g = -2 * C * m * Y
        return 0.5 * (W ** 2).sum() + C * (m ** 2).sum(), np.concatenate([(W + X.T @ g).ravel(), g.sum(0)])

    r = minimize(obj, np.zeros(d * 10 + 10), jac=True, method="L-BFGS-B", options={"maxiter": 20 if S else 1000})
    return r.x[:d * 10].reshape(d, 10), r.x[d * 10:], r


def evaluate(method, Fp, Ft, step):
    for s, (itr, iva) in enumerate(draws):
        Ftr, Fva = Fp[np.searchsorted(pool, itr)].astype(np.float64), Fp[np.searchsorted(pool, iva)].astype(np.float64)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-5
        Ftr, Fva, Fte = (Ftr - mu) / sd, (Fva - mu) / sd, (Ft - mu) / sd
        best = None
        for C in CS:
            t = time.time(); W, b, r = fit_svm(Ftr, ytr[itr], C)
            va = float(((Fva @ W + b).argmax(1) == ytr[iva]).mean())
            if run:
                run.log(dict(fit_val_acc=va, fit_C=C, fit_iters=r.nit, fit_secs=time.time() - t, fit_objective=float(r.fun),
                             fit_grad_norm=float(np.linalg.norm(r.jac)), fit_converged=int(r.success), weight_norm=float(np.linalg.norm(W))))
            if best is None or va > best[0]: best = (va, C, W, b, r)
        va, C, W, b, r = best
        pred = (Fte @ W + b).argmax(1)
        row = dict(method=method, draw=s, C=C, val_acc=va, test_acc=float((pred == yte).mean()),
                   train_acc=float(((Ftr @ W + b).argmax(1) == ytr[itr]).mean()), converged=bool(r.success), iters=int(r.nit),
                   per_class_acc=[float((pred[yte == k] == k).mean()) for k in range(10)])
        res["fits"].append(row); save(); print(json.dumps({k: v for k, v in row.items() if k != "per_class_acc"}), flush=True)
        if run:
            acc = [x["test_acc"] for x in res["fits"] if x["method"] == method]
            run.log({"test_acc": row["test_acc"], "val_acc": va, "train_acc": row["train_acc"], "best_C": C, "draw": s, "method_index": step,
                     "running_mean_test_acc": float(np.mean(acc)), "running_std_test_acc": float(np.std(acc)),
                     "worst_class_acc": min(row["per_class_acc"]), "elapsed_s": time.time() - t0,
                     "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                     "per_class_acc_hist": wandb.Histogram(row["per_class_acc"])})


methods = [("trained_D", load_trained)] + [(f"random_D_seed{s}", lambda s=s: random_D(s)) for s in RAND_SEEDS] + [("raw_pixels", None)]
for step, (name, make) in enumerate(methods):
    with stage(f"features_{name}", 1800):
        if make is None: Fp, Ft = Xp.reshape(len(Xp), -1), Xt.reshape(len(Xt), -1)
        else:
            D = make(); calibrate(D); t = time.time(); Fp, Ft = features(D, Xp), features(D, Xt)
            if run: run.log(dict(img_per_s=(len(Xp) + len(Xt)) / (time.time() - t), n_features=Fp.shape[1], feat_mean=float(Ft.mean()),
                                 feat_std=float(Ft.std()), feat_dead_frac=float((Ft.std(0) < 1e-6).mean())))
    with stage(f"svm_{name}", 2400): evaluate(name, Fp, Ft, step)

with stage("summary", 300):
    acc = lambda m: np.array([x["test_acc"] for x in res["fits"] if x["method"] == m])
    T, P = acc("trained_D"), acc("raw_pixels"); R = np.stack([acc(f"random_D_seed{s}") for s in RAND_SEEDS]).mean(0)   # per draw, mean over inits
    summ = {m: dict(mean=float(acc(m).mean()), std=float(acc(m).std(ddof=1))) for m, _ in methods}
    cmp = {n: dict(gap_points=float(100 * (T - B).mean()), wins=int((T > B).sum()), draws=len(T),
                   passed=bool(100 * (T - B).mean() >= 1.0 and (T > B).sum() >= 0.9 * len(T))) for n, B in [("random_D", R), ("raw_pixels", P)]}
    n_pass = sum(c["passed"] for c in cmp.values())
    res.update(summary=summ, comparisons=cmp, verdict="SMOKE" if S else ["FAIL", "PARTIAL", "PASS"][n_pass])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4)); names = list(summ)
    plt.bar(names, [100 * summ[m]["mean"] for m in names], yerr=[100 * summ[m]["std"] for m in names], capsize=4)
    for i, m in enumerate(names): plt.plot([i] * len(acc(m)), 100 * acc(m), "k.", ms=4)
    plt.ylabel("test accuracy (%)"); plt.title(f"linear L2-SVM, {10 * PER_CLASS} labels, {N_DRAWS} draws"); plt.xticks(rotation=15)
    plt.tight_layout(); plt.savefig(out / "feature_accuracy.png", dpi=130)
    if run:
        run.log({"accuracy_table": wandb.Table(columns=["method", "draw", "C", "test_acc"], data=[[x[k] for k in ["method", "draw", "C", "test_acc"]] for x in res["fits"]]),
                 "accuracy_plot": wandb.Image(str(out / "feature_accuracy.png"))})
        run.finish()
print(json.dumps(dict(summary=summ, comparisons=cmp, verdict=res["verdict"]), indent=1), flush=True)
