"""Velickovic et al. 2017, Graph Attention Networks, numpy only, manual backward.

Layer (Eq. 1-4, concat of K heads):  z_ij = LeakyReLU_0.2(a_dst . Wh_i + a_src . Wh_j) for j in N(i) + {i},
alpha_ij = softmax_j(z_ij), h_i' = ELU( concat_k  sum_j drop(alpha_ij) W h_j ) + bias.  Output layer: 1 head, no ELU.
`mode` swaps only the coefficients so the ablation is clean:  gat (learned), uniform (1/deg_i), gcn (1/sqrt(d_i d_j)).
Edges are stored sorted by destination so the softmax is a segment op (reduceat), no dense N x N matrix anywhere.
scipy is used only to unpickle the Planetoid files and for the sparse input matrix / scatter matrix.
"""
import pickle, ssl, time, urllib.request, warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp

# numpy 2 + macOS Accelerate raises spurious FP-flag warnings on finite matmuls; every result is checked finite by the gradcheck and the runs
warnings.filterwarnings("ignore", message=".*encountered in matmul")
HERE = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.{ds}."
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


def _fetch(data_dir, ds):
    data_dir.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        p = data_dir / f"ind.{ds}.{n}"
        if p.exists() and p.stat().st_size > 0:
            continue
        last = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(RAW.format(ds=ds) + n, headers={"User-Agent": "Mozilla/5.0"}), timeout=60, context=_ctx()) as r:
                    p.write_bytes(r.read())
                last = None
                break
            except Exception as e:  # retry, then fail loudly
                last = e
                time.sleep(2)
        if last is not None:
            raise RuntimeError(f"download of ind.{ds}.{n} failed: {last}")


def load_planetoid(ds="cora", data_dir=None):
    """Returns X (N,F) row-normalised sparse csr, graph dict (src, dst sorted by dst, ptr, n; self loops included), labels (N,), split idx.
    Citeseer has test ids with gaps (isolated nodes missing from tx); they are zero-padded like Kipf's loader."""
    data_dir = Path(data_dir) if data_dir else HERE / "data"
    _fetch(data_dir, ds)
    ld = lambda n: _Unpickler(open(data_dir / f"ind.{ds}.{n}", "rb"), encoding="latin1").load()
    x, y, tx, ty, allx, ally, graph = [ld(n) for n in NAMES[:7]]
    test_idx = np.array([int(l) for l in open(data_dir / f"ind.{ds}.test.index")])
    test_sorted = np.sort(test_idx)
    if ds == "citeseer":
        full = np.arange(test_sorted.min(), test_sorted.max() + 1)
        tx_e = sp.lil_matrix((len(full), x.shape[1])); tx_e[test_sorted - test_sorted.min(), :] = tx; tx = tx_e.tocsr()
        ty_e = np.zeros((len(full), y.shape[1])); ty_e[test_sorted - test_sorted.min(), :] = ty; ty = ty_e
    X = sp.vstack([allx, tx]).tolil(); X[test_idx, :] = X[test_sorted, :]
    Y = np.vstack([ally, ty]); Y[test_idx] = Y[test_sorted]
    X = X.toarray().astype(np.float64)
    n = X.shape[0]
    rs = X.sum(1, keepdims=True)
    X = sp.csr_matrix(X / np.where(rs == 0, 1.0, rs))
    pairs = {(i, j) for i, nb in graph.items() for j in nb if i != j}
    pairs |= {(j, i) for i, j in pairs}
    pairs |= {(i, i) for i in range(n)}  # every node attends to itself, also makes every softmax segment non-empty
    e = np.array(sorted(pairs, key=lambda p: (p[1], p[0])))  # sort by destination
    src, dst = e[:, 0], e[:, 1]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=n))])
    lab = Y.argmax(1)
    split = dict(train=np.arange(len(y)), val=np.arange(len(y), len(y) + 500), test=test_sorted)
    return X, dict(src=src, dst=dst, ptr=ptr, n=n), lab, split


def glorot(rng, fi, fo, shape=None):
    r = np.sqrt(6.0 / (fi + fo))
    return rng.uniform(-r, r, shape or (fi, fo))


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class GAT:
    """params per layer in this order: W (din, K*F), a_src (K,F), a_dst (K,F), b (K*F). self.params is the flat list."""

    _bug = None  # test hook: gradcheck injects a wrong backward here to show what a real bug looks like

    def __init__(self, din, heads, hid, ncls, graph, rng, mode="gat", p_in=0.6, p_att=0.6, l2=5e-4, p_feat=0.0):
        self.p_feat = p_feat  # authors' code: dropout on W h used in the aggregation, after the attention logits are computed
        self.layers = [(heads, hid), (1, ncls)]
        self.params, d = [], din
        for K, F in self.layers:
            self.params += [glorot(rng, d, K * F), glorot(rng, F, 1, (K, F)), glorot(rng, F, 1, (K, F)), np.zeros(K * F)]
            d = K * F
        self.g, self.mode, self.p_in, self.p_att, self.l2, self.rng = graph, mode, p_in, p_att, l2, rng
        n, src = graph["n"], graph["src"]
        self.M_src = sp.csr_matrix((np.ones(len(src)), (src, np.arange(len(src)))), shape=(n, len(src)))  # scatter-add by source node
        self.deg = np.diff(graph["ptr"]).astype(np.float64)  # in-degree incl. self loop
        self.cache = []

    def reg_params(self):  # L2 on W and attention vectors, not on biases (as in the original code)
        return [p for i, p in enumerate(self.params) if i % 4 != 3]

    def _drop(self, shape_or_nnz, p):
        return (self.rng.random(shape_or_nnz) >= p) / (1 - p)

    def forward(self, X, train=True):
        g = self.g
        src, dst, ptr, n = g["src"], g["dst"], g["ptr"][:-1], g["n"]
        self.cache, H = [], X
        for l, (K, F) in enumerate(self.layers):
            W, a_s, a_d, b = self.params[4 * l:4 * l + 4]
            if train and self.p_in > 0 and sp.issparse(H):  # input layer: dropout only on nonzeros, same as Kipf's sparse dropout
                m = self._drop(H.nnz, self.p_in); Hd = H.copy(); Hd.data = Hd.data * m
            elif train and self.p_in > 0:
                m = self._drop(H.shape, self.p_in); Hd = H * m
            else:
                m, Hd = None, H
            Wh = (Hd @ W).reshape(n, K, F)
            s_s, s_d = (Wh * a_s).sum(-1), (Wh * a_d).sum(-1)
            z = s_d[dst] + s_s[src]
            if self.mode == "gat":
                e = np.where(z > 0, z, 0.2 * z)
                ex = np.exp(e - np.maximum.reduceat(e, ptr, axis=0)[dst])
                alpha = ex / np.add.reduceat(ex, ptr, axis=0)[dst]
            elif self.mode == "uniform":
                alpha = np.repeat((1.0 / self.deg[dst])[:, None], K, 1)
            else:  # gcn: D^-1/2 (A+I) D^-1/2
                alpha = np.repeat((1.0 / np.sqrt(self.deg[dst] * self.deg[src]))[:, None], K, 1)
            mf = self._drop(Wh.shape, self.p_feat) if train and self.p_feat > 0 else None
            Wa = Wh * mf if mf is not None else Wh
            am = self._drop(alpha.shape, self.p_att) if train and self.p_att > 0 else None
            ad = alpha * am if am is not None else alpha
            out = np.add.reduceat(ad[:, :, None] * Wa[src], ptr, axis=0).reshape(n, K * F) + b
            self.cache.append(dict(Hd=Hd, m=m, Wh=Wh, Wa=Wa, mf=mf, z=z, alpha=alpha, am=am, ad=ad, out=out))
            H = elu(out) if l < len(self.layers) - 1 else out
        return H

    def loss(self, logits, y, idx):
        z = logits[idx] - logits[idx].max(1, keepdims=True)
        ce = -(z - np.log(np.exp(z).sum(1, keepdims=True)))[np.arange(len(idx)), y[idx]].mean()
        return ce, 0.5 * self.l2 * sum(np.sum(p ** 2) for p in self.reg_params())

    def backward(self, logits, y, idx):
        g = self.g
        src, dst, ptr, n = g["src"], g["dst"], g["ptr"][:-1], g["n"]
        z = logits[idx] - logits[idx].max(1, keepdims=True)
        pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
        pr[np.arange(len(idx)), y[idx]] -= 1.0
        dout = np.zeros_like(logits); dout[idx] = pr / len(idx)
        grads = [None] * len(self.params)
        for l in range(len(self.layers) - 1, -1, -1):
            K, F = self.layers[l]
            W, a_s, a_d, _ = self.params[4 * l:4 * l + 4]
            c = self.cache[l]
            Wh, alpha, ad = c["Wh"], c["alpha"], c["ad"]
            db = dout.sum(0)
            do3 = dout.reshape(n, K, F)
            dWh = (self.M_src @ (ad[:, :, None] * do3[dst]).reshape(len(src), K * F)).reshape(n, K, F)  # out_i = sum_e ad_e Wh_src(e)
            if c["mf"] is not None:
                dWh = dWh * c["mf"]
            da_s, da_d = np.zeros((K, F)), np.zeros((K, F))
            if self.mode == "gat":
                dad = (do3[dst] * c["Wa"][src]).sum(-1)                     # d loss / d (alpha after dropout)
                dal = dad * c["am"] if c["am"] is not None else dad
                ssum = np.add.reduceat(alpha * dal, ptr, axis=0) * (self._bug != "no_softmax_term")       # softmax backward: alpha * (dalpha - sum_j alpha_j dalpha_j)
                dz = alpha * (dal - ssum[dst]) * np.where(c["z"] > 0, 1.0, 0.2)  # LeakyReLU 0.2
                ds_d = np.add.reduceat(dz, ptr, axis=0)                # z_e = s_dst[dst(e)] + s_src[src(e)]
                ds_s = self.M_src @ dz
                dWh += ds_d[:, :, None] * a_d + ds_s[:, :, None] * a_s
                da_d, da_s = (ds_d[:, :, None] * Wh).sum(0), (ds_s[:, :, None] * Wh).sum(0)
            dWh = dWh.reshape(n, K * F)
            grads[4 * l:4 * l + 4] = [np.asarray(c["Hd"].T @ dWh), da_s, da_d, db]
            if l > 0:
                dH = dWh @ W.T
                if c["m"] is not None:
                    dH = dH * c["m"]
                o = self.cache[l - 1]["out"]
                dout = dH * np.where(o > 0, 1.0, np.exp(np.minimum(o, 0)))  # ELU'
        for i in range(len(self.params)):
            if i % 4 != 3:
                grads[i] = grads[i] + self.l2 * self.params[i]
        return grads


class Adam:
    def __init__(self, params, lr=0.005, b1=0.9, b2=0.999, eps=1e-8):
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


def norm_entropy(alpha, graph):
    """per-node attention entropy / log(deg), averaged over nodes with deg > 1 (1.0 = exactly uniform). (N,K) -> mean over nodes."""
    deg = np.diff(graph["ptr"]).astype(float)
    ent = -np.add.reduceat(alpha * np.log(np.maximum(alpha, 1e-30)), graph["ptr"][:-1], axis=0)
    m = deg > 1
    return ent[m] / np.log(deg[m])[:, None]


def attn_stats(alpha, g, y, bins=50):
    """alpha (E,K) eval attention. Histograms, distance from uniform, attention mass on same-label neighbours (head average)."""
    src, dst, n = g["src"], g["dst"], g["n"]
    deg = np.diff(g["ptr"]).astype(float)
    K = alpha.shape[1]
    rel = alpha * deg[dst][:, None]                                    # 1.0 = exactly uniform
    multi = deg[dst] > 1
    nent = norm_entropy(alpha, g)
    nonself = src != dst
    am = alpha.mean(1)
    same = (y[src] == y[dst]) & nonself
    mass = np.bincount(dst, weights=am * same, minlength=n); tot = np.bincount(dst, weights=am * nonself, minlength=n)
    cnt_s = np.bincount(dst, weights=same.astype(float), minlength=n); cnt = np.bincount(dst, weights=nonself.astype(float), minlength=n)
    ok = cnt > 0
    return dict(alpha_hist=np.histogram(alpha.ravel(), bins=bins, range=(0, 1))[0].tolist(),
                rel_hist=np.histogram(np.log2(rel[multi].ravel()), bins=bins, range=(-3, 3))[0].tolist(),
                norm_entropy_mean=float(nent.mean()), norm_entropy_per_head=nent.mean(0).tolist(),
                rel_abs_dev=float(np.abs(rel[multi] - 1).mean()), rel_std=float(rel[multi].std()),
                same_label_mass=float((mass[ok] / np.maximum(tot[ok], 1e-12)).mean()), same_label_uniform=float((cnt_s[ok] / cnt[ok]).mean()),
                rel_std_per_head=[float(rel[multi][:, k].std()) for k in range(K)])


def train(X, graph, y, split, mode="gat", heads=8, hid=8, p_in=0.6, p_att=0.6, l2=5e-4, lr=0.005, epochs=1000, patience=100,
          seed=0, log=None, p_feat=0.0):
    """One run. Early stopping as in the original code: the patience counter resets when val acc or val loss improves, the checkpoint
    is taken when both improve, stop after `patience` epochs with neither; test acc is reported with the checkpoint restored."""
    rng = np.random.default_rng(seed)
    C = int(y.max()) + 1
    net = GAT(X.shape[1], heads, hid, C, graph, rng, mode, p_in, p_att, l2, p_feat)
    opt = Adam(net.params, lr)
    tr, va, te = split["train"], split["val"], split["test"]
    hist = {k: [] for k in ["train_loss", "train_ce", "l2_term", "train_acc", "val_loss", "val_acc", "test_acc", "grad_norm_W1", "grad_norm_a1",
                            "grad_norm_W2", "w_norm_W1", "update_ratio_W1", "hidden_act_mean", "hidden_frac_neg", "logit_std",
                            "attn1_norm_entropy", "attn1_max_mean", "attn2_norm_entropy", "bad_count", "epoch_time_s"]}
    ptr = graph["ptr"][:-1]
    best_acc, best_loss, bad, ck, ck_ep = -1.0, np.inf, 0, None, 0
    stop = epochs
    for ep in range(1, epochs + 1):
        t0 = time.time()
        out = net.forward(X, True)
        ce, reg = net.loss(out, y, tr)
        gr = net.backward(out, y, tr)
        ratios = opt.step(gr)
        ev = net.forward(X, False)  # eval pass on the updated weights, no dropout
        vce, _ = net.loss(ev, y, va)
        vacc = acc(ev, y, va)
        c1, c2 = net.cache
        if vacc >= best_acc or vce <= best_loss:
            if vacc >= best_acc and vce <= best_loss:
                ck, ck_ep = [p.copy() for p in net.params], ep
            best_acc, best_loss, bad = max(best_acc, vacc), min(best_loss, vce), 0
        else:
            bad += 1
        nan = float("nan")
        row = dict(train_loss=ce + reg, train_ce=ce, l2_term=reg, train_acc=acc(ev, y, tr), val_loss=vce, val_acc=vacc, test_acc=acc(ev, y, te),
                   grad_norm_W1=float(np.linalg.norm(gr[0])), grad_norm_a1=float(np.linalg.norm(gr[1]) + np.linalg.norm(gr[2])),
                   grad_norm_W2=float(np.linalg.norm(gr[4])), w_norm_W1=float(np.linalg.norm(net.params[0])), update_ratio_W1=float(ratios[0]),
                   hidden_act_mean=float(elu(c1["out"]).mean()), hidden_frac_neg=float((c1["out"] < 0).mean()), logit_std=float(ev.std()),
                   attn1_norm_entropy=float(norm_entropy(c1["alpha"], graph).mean()) if mode == "gat" else nan,
                   attn1_max_mean=float(np.maximum.reduceat(c1["alpha"], ptr, axis=0).mean()),
                   attn2_norm_entropy=float(norm_entropy(c2["alpha"], graph).mean()) if mode == "gat" else nan,
                   bad_count=bad, epoch_time_s=time.time() - t0)
        for k, v in row.items():
            hist[k].append(float(v))
        if log:
            log(dict(epoch=ep, **row))
        if bad >= patience:
            stop = ep
            break
    test_at_stop = hist["test_acc"][-1]
    if ck is not None:
        for p, c in zip(net.params, ck):
            p[...] = c
    ev = net.forward(X, False)
    hist.update(stop_epoch=stop, ckpt_epoch=ck_ep, test_acc_final=acc(ev, y, te), val_acc_final=acc(ev, y, va), test_acc_at_stop=test_at_stop,
                params=net.params, net=net)
    return hist
