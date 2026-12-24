"""Kipf & Welling 2016, Semi-supervised classification with GCNs, numpy only, manual backward.

Model (Eq. 9, no bias):  H_{l+1} = act( A_hat @ dropout(H_l) @ W_l ),  A_hat = D~^-1/2 (A+I) D~^-1/2.
Loss: masked cross entropy on the labelled nodes + L2 on the first layer weights only.
scipy is used only to unpickle the Planetoid files, everything else is numpy.
"""
import pickle, ssl, time, urllib.request
from pathlib import Path
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.cora."
NAMES = ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]


class _Unpickler(pickle.Unpickler):
    # the Planetoid files are python2 pickles of scipy sparse + numpy; refuse anything else
    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "scipy", "collections", "builtins", "__builtin__"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def _ctx():
    try:  # python.org macOS builds ship no CA bundle; certifi fixes it when present
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return None


def _fetch(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        p = data_dir / f"ind.cora.{n}"
        if p.exists() and p.stat().st_size > 0:
            continue
        last = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(RAW + n, headers={"User-Agent": "Mozilla/5.0"}), timeout=60, context=_ctx()) as r:
                    p.write_bytes(r.read())
                last = None
                break
            except Exception as e:  # retry, then fail loudly
                last = e
                time.sleep(2)
        if last is not None:
            raise RuntimeError(f"download of ind.cora.{n} failed: {last}")


def load_cora(data_dir=None):
    """Planetoid Cora: X (2708,1433) row-normalised, A (2708,2708) binary symmetric no self loops, y (2708,) int, split idx."""
    data_dir = Path(data_dir) if data_dir else HERE / "data"
    _fetch(data_dir)
    ld = lambda n: _Unpickler(open(data_dir / f"ind.cora.{n}", "rb"), encoding="latin1").load()
    x, y, tx, ty, allx, ally, graph = [ld(n) for n in NAMES[:7]]
    test_idx = np.array([int(l) for l in open(data_dir / "ind.cora.test.index")])
    test_sorted = np.sort(test_idx)
    X = np.vstack([allx.toarray(), tx.toarray()]).astype(np.float64)
    Y = np.vstack([ally, ty])
    X[test_idx] = X[test_sorted]
    Y[test_idx] = Y[test_sorted]
    n = X.shape[0]
    A = np.zeros((n, n))
    for i, nb in graph.items():
        for j in nb:
            A[i, j] = A[j, i] = 1.0
    np.fill_diagonal(A, 0.0)
    rs = X.sum(1, keepdims=True)
    X = sp.csr_matrix(X / np.where(rs == 0, 1.0, rs))  # row-normalise features, keep sparse (1.3% nonzero)
    lab = Y.argmax(1)
    split = dict(train=np.arange(len(y)), val=np.arange(len(y), len(y) + 500), test=test_sorted)
    return X, A, lab, split


def propagation_matrix(A, kind):
    """kind: renorm = D~^-1/2 (A+I) D~^-1/2 (Eq. 8); ipa = I + D^-1/2 A D^-1/2 (Eq. 7, no renorm);
    sym = D^-1/2 A D^-1/2 (no self loop); raw = A; mlp = I (no graph)."""
    n = A.shape[0]
    I = np.eye(n)
    def sym(M):
        d = M.sum(1)
        di = np.where(d > 0, d ** -0.5, 0.0)
        return di[:, None] * M * di[None, :]
    return sp.csr_matrix(dict(renorm=lambda: sym(A + I), ipa=lambda: I + sym(A), sym=lambda: sym(A), raw=lambda: A.copy(), mlp=lambda: I)[kind]())


def glorot(rng, fi, fo):
    r = np.sqrt(6.0 / (fi + fo))
    return rng.uniform(-r, r, (fi, fo))


class GCN:
    def __init__(self, dims, A_hat, rng, dropout=0.5, l2=5e-4):
        self.W = [glorot(rng, a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.A, self.p, self.l2 = A_hat, dropout, l2
        self.rng = rng

    def forward(self, X, train=True):
        """returns logits; caches what backward needs."""
        self.cache, H = [], X
        L = len(self.W)
        for l, W in enumerate(self.W):
            if train and self.p > 0 and sp.issparse(H):
                # input layer: dropout only on the nonzeros (zeros stay zero), same as Kipf's sparse dropout
                m = (self.rng.random(H.nnz) >= self.p) / (1 - self.p)
                Hd = H.copy()
                Hd.data = Hd.data * m
            elif train and self.p > 0:
                m = (self.rng.random(H.shape) >= self.p) / (1 - self.p)  # inverted dropout on the layer input
                Hd = H * m
            else:
                m, Hd = None, H
            P = Hd @ W
            Z = self.A @ P
            self.cache.append((Hd, m, Z))
            H = np.maximum(Z, 0) if l < L - 1 else Z
        return H

    def loss(self, logits, y, idx):
        z = logits[idx]
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        ce = -lp[np.arange(len(idx)), y[idx]].mean()
        reg = 0.5 * self.l2 * np.sum(self.W[0] ** 2)  # first layer only, like tf.nn.l2_loss
        return ce, reg

    def backward(self, logits, y, idx):
        z = logits[idx]
        z = z - z.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
        pr[np.arange(len(idx)), y[idx]] -= 1.0
        dZ = np.zeros_like(logits)
        dZ[idx] = pr / len(idx)
        grads = [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            Hd, m, Z = self.cache[l]
            dP = self.A.T @ dZ            # Z = A P  ->  dP = A^T dZ
            grads[l] = Hd.T @ dP          # P = Hd W ->  dW = Hd^T dP
            if l > 0:
                dH = dP @ self.W[l].T
                if m is not None:  # l > 0 so the layer input is dense
                    dH = dH * m
                dZ = dH * (self.cache[l - 1][2] > 0)  # relu of the previous layer
        grads[0] = grads[0] + self.l2 * self.W[0]
        return grads


class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(w) for w in params]
        self.v = [np.zeros_like(w) for w in params]

    def step(self, grads):
        self.t += 1
        ratios = []
        for w, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            upd = self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)
            w -= upd
            ratios.append(np.linalg.norm(upd) / (np.linalg.norm(w) + 1e-12))
        return ratios


def acc(logits, y, idx):
    return float((logits[idx].argmax(1) == y[idx]).mean())


def train(X, y, split, A_hat, depth=2, hidden=16, dropout=0.5, l2=5e-4, lr=0.01, epochs=200, patience=10,
          seed=0, log=None):
    """One run. Early stopping per paper: stop when val loss has not decreased for `patience` epochs.
    log(epoch_dict) is called every epoch (wandb hook). Returns history dict of per-epoch lists + summary."""
    rng = np.random.default_rng(seed)
    C = int(y.max()) + 1
    dims = [X.shape[1]] + [hidden] * (depth - 1) + [C]
    net = GCN(dims, A_hat, rng, dropout, l2)
    opt = Adam(net.W, lr)
    tr, va, te = split["train"], split["val"], split["test"]
    hist = {k: [] for k in ["train_loss", "train_ce", "l2_term", "train_acc", "val_loss", "val_acc", "test_acc", "grad_norm_w0",
                            "grad_norm_wlast", "w_norm_w0", "w_norm_wlast", "update_ratio_w0", "hidden_act_mean",
                            "hidden_frac_zero", "logit_std", "epoch_time_s"]}
    best, bad, stop = np.inf, 0, epochs
    for ep in range(1, epochs + 1):
        t0 = time.time()
        out = net.forward(X, True)
        ce, reg = net.loss(out, y, tr)
        g = net.backward(out, y, tr)
        ratios = opt.step(g)
        ev = net.forward(X, False)  # eval pass uses the updated weights, no dropout
        vce, _ = net.loss(ev, y, va)
        hid = net.cache[0][2] if len(net.W) > 1 else ev
        h = np.maximum(hid, 0) if len(net.W) > 1 else hid
        row = dict(train_loss=ce + reg, train_ce=ce, l2_term=reg, train_acc=acc(ev, y, tr), val_loss=vce, val_acc=acc(ev, y, va),
                   test_acc=acc(ev, y, te), grad_norm_w0=float(np.linalg.norm(g[0])), grad_norm_wlast=float(np.linalg.norm(g[-1])),
                   w_norm_w0=float(np.linalg.norm(net.W[0])), w_norm_wlast=float(np.linalg.norm(net.W[-1])),
                   update_ratio_w0=float(ratios[0]), hidden_act_mean=float(h.mean()), hidden_frac_zero=float((h <= 0).mean()),
                   logit_std=float(ev.std()), epoch_time_s=time.time() - t0)
        for k, v in row.items():
            hist[k].append(float(v))
        if log:
            log(dict(epoch=ep, **row))
        if vce < best:
            best, bad = vce, 0
        else:
            bad += 1
            if patience and bad >= patience:
                stop = ep
                break
    else:
        stop = epochs
    hist["stop_epoch"] = stop
    hist["test_acc_final"] = hist["test_acc"][-1]
    hist["val_acc_final"] = hist["val_acc"][-1]
    hist["weights"] = net.W
    return hist
