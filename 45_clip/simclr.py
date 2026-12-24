"""SimCLR (Chen et al. 2020, arXiv 2002.05709) in numpy with a hand-written backward.
Pieces: CIFAR-10 loader, numpy augmentations, plain conv encoder f + 2-layer MLP head g, NT-Xent (Eq. 1), Adam, linear probe."""
import os, time, math, pickle, shutil, tarfile, urllib.request, numpy as np
from layers import Conv, BN, Act, Linear, Seq

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32); STD = np.array([0.2470, 0.2435, 0.2616], np.float32)


# ---------------------------------------------------------------- data
def load_cifar():
    """Returns xtr (50000,32,32,3) uint8, ytr, xte, yte. Downloads the official tarball on first use."""
    d = os.path.join(DATA, "cifar-10-batches-py")
    if not os.path.isdir(d):
        os.makedirs(DATA, exist_ok=True); tgz = os.path.join(DATA, "cifar-10-python.tar.gz")
        import ssl
        try: import certifi; ctx = ssl.create_default_context(cafile=certifi.where())   # python.org builds on macOS ship no CA bundle
        except ImportError: ctx = None
        for t in range(3):
            try:
                print("downloading", URL, flush=True)
                with urllib.request.urlopen(URL, context=ctx, timeout=120) as r, open(tgz, "wb") as f: shutil.copyfileobj(r, f)
                break
            except Exception as e:
                print("download retry", t, e, flush=True); time.sleep(5)
        else: raise RuntimeError("CIFAR-10 download failed 3 times")
        with tarfile.open(tgz) as tf: tf.extractall(DATA)
    def rd(f):
        with open(os.path.join(d, f), "rb") as fh: b = pickle.load(fh, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(b[b"labels"])
    tr = [rd(f"data_batch_{i}") for i in range(1, 6)]; te = rd("test_batch")
    return np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr]), te[0], te[1]


# ---------------------------------------------------------------- augmentations (batched, numpy; images float32 NHWC in [0,1])
def crop_resize_flip(x, rng, scale=(0.2, 1.0), flip=True):
    """Random resized crop (area in `scale`, aspect 3/4..4/3, bilinear back to 32x32) + horizontal flip p=0.5."""
    N, S = x.shape[0], x.shape[1]
    area = rng.uniform(*scale, N) * S * S; ar = np.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3), N))
    w = np.minimum(np.sqrt(area * ar), S); h = np.minimum(np.sqrt(area / ar), S)
    x0 = rng.uniform(0, 1, N) * (S - w); y0 = rng.uniform(0, 1, N) * (S - h)
    g = (np.arange(S) + 0.5) / S
    ys = np.clip(y0[:, None] + g * h[:, None] - 0.5, 0, S - 1); xs = np.clip(x0[:, None] + g * w[:, None] - 0.5, 0, S - 1)
    if flip: xs = np.where((rng.random(N) < 0.5)[:, None], xs[:, ::-1], xs)
    yi, xi = np.floor(ys).astype(int), np.floor(xs).astype(int)
    wy = (ys - yi)[:, :, None, None].astype(np.float32); wx = (xs - xi)[:, None, :, None].astype(np.float32)
    y1, x1 = np.minimum(yi + 1, S - 1), np.minimum(xi + 1, S - 1); n = np.arange(N)[:, None, None]
    gt = lambda a, b: x[n, a[:, :, None], b[:, None, :]]
    return (gt(yi, xi) * (1 - wy) * (1 - wx) + gt(yi, x1) * (1 - wy) * wx + gt(y1, xi) * wy * (1 - wx) + gt(y1, x1) * wy * wx).astype(np.float32)


def _gray(x): return (x * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True)


_T = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32); _Ti = np.linalg.inv(_T)


def color_distort(x, rng, s=0.5, p_jit=0.8, p_gray=0.2):
    """Colour jitter (brightness, contrast, saturation 0.8s, hue 0.2s) with prob 0.8, then grayscale with prob 0.2 (Appendix A)."""
    N = x.shape[0]; u = lambda a: rng.uniform(1 - a, 1 + a, (N, 1, 1, 1)).astype(np.float32)
    y = np.clip(x * u(0.8 * s), 0, 1)                                                          # brightness
    m = _gray(y).mean((1, 2, 3), keepdims=True); y = np.clip((y - m) * u(0.8 * s) + m, 0, 1)   # contrast
    g = _gray(y); y = np.clip((y - g) * u(0.8 * s) + g, 0, 1)                                  # saturation
    th = rng.uniform(-0.2 * s, 0.2 * s, N) * 2 * np.pi; c, sn = np.cos(th), np.sin(th)         # hue: rotate chroma plane in YIQ
    R = np.zeros((N, 3, 3), np.float32); R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -sn; R[:, 2, 1] = sn; R[:, 2, 2] = c
    y = np.clip(np.einsum("nij,nhwj->nhwi", _Ti[None] @ R @ _T[None], y), 0, 1)               # ponytail: fixed jitter order (paper randomises it)
    y = np.where((rng.random(N) < p_jit)[:, None, None, None], y, x)
    return np.where((rng.random(N) < p_gray)[:, None, None, None], np.broadcast_to(_gray(y), y.shape), y).astype(np.float32)


def augment(xu8, rng, mode):
    """mode: crop (crop+resize+flip only) | color (colour only) | crop_color (default). Returns normalised NCHW float32."""
    x = xu8.astype(np.float32) / 255
    if mode in ("crop", "crop_color"): x = crop_resize_flip(x, rng)
    if mode in ("color", "crop_color"): x = color_distort(x, rng)
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(0, 3, 1, 2))


def prep(xu8): return np.ascontiguousarray(((xu8.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))


# ---------------------------------------------------------------- model
class GAP:
    def __init__(s_): s_.p = {}; s_.g = {}
    def forward(s_, x, train=True): s_.shape = x.shape; return x.mean((2, 3))
    def backward(s_, dy): N, C, H, W = s_.shape; return np.broadcast_to(dy[:, :, None, None] / (H * W), s_.shape).copy()


def he(cin, k): return math.sqrt(2 / (cin * k * k))


class SimCLR:
    """f: conv(s1)-BN-ReLU, then conv(s2)-BN-ReLU per extra width, global avg pool -> h (widths[-1]).  g: Linear-ReLU-Linear or identity (head=None)."""
    def __init__(s_, rng, widths=(16, 32, 64, 96), head="mlp", zdim=64, dtype=np.float32):
        L, cin = [], 3
        for i, c in enumerate(widths):
            L += [Conv(cin, c, 3, 1 if i == 0 else 2, 1, rng, he(cin, 3), dtype), BN(c, dtype), Act("relu")]; cin = c
        s_.enc = Seq(L + [GAP()]); s_.hdim = cin; s_.head_kind = head
        s_.head = Seq([Linear(cin, cin, rng, he(cin, 1), dtype), Act("relu"), Linear(cin, zdim, rng, he(cin, 1), dtype)]) if head == "mlp" else None

    def forward(s_, x, train=True):
        s_.h = s_.enc.forward(x, train); s_.z = s_.head.forward(s_.h, train) if s_.head else s_.h
        return s_.h, s_.z

    def backward(s_, dz):
        dh = s_.head.backward(dz) if s_.head else dz; s_.enc.backward(dh)

    def params(s_): return s_.enc.params() + (s_.head.params() if s_.head else [])


def ntxent(z, tau, stats=False):
    """Eq. 1 averaged over all 2N anchors. Rows i and i+N are the two views of image i. Returns loss, dL/dz (and stats)."""
    n2 = z.shape[0]; N = n2 // 2; idx = np.arange(n2); pos = (idx + N) % n2
    nrm = np.linalg.norm(z, axis=1, keepdims=True); zn = z / nrm
    C = zn @ zn.T; S = C / tau; np.fill_diagonal(S, -np.inf)
    S = S - S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
    loss = -np.log(P[idx, pos]).mean()
    dS = P.copy(); dS[idx, pos] -= 1; dS /= n2                      # dL/d(logit_ik); diagonal is 0 because P_ii = 0
    dzn = (dS + dS.T) @ zn / tau                                    # sim matrix is symmetric in zn: row and column both carry gradient
    dz = (dzn - zn * (zn * dzn).sum(1, keepdims=True)) / nrm        # back through the l2 normalisation
    if not stats: return loss, dz
    m = np.ones((n2, n2), bool); np.fill_diagonal(m, False); m[idx, pos] = False
    Cm = C.copy(); np.fill_diagonal(Cm, -np.inf)
    return loss, dz, dict(pos_sim=float(C[idx, pos].mean()), neg_sim=float(C[m].mean()), top1=float((Cm.argmax(1) == pos).mean()),
                          pos_sims=C[idx, pos], neg_sims=C[m])


class Adam:
    def __init__(s_, params, b1=0.9, b2=0.999, wd=1e-6):
        s_.P, s_.b1, s_.b2, s_.wd, s_.t = params, b1, b2, wd, 0
        s_.m = [np.zeros_like(p) for _, p, _, _ in params]; s_.v = [np.zeros_like(p) for _, p, _, _ in params]

    def step(s_, lr):
        s_.t += 1; gn = 0.0
        for i, (_, p, gd, k) in enumerate(s_.P):
            g = gd[k] + s_.wd * p; gn += float((gd[k] ** 2).sum())
            s_.m[i] = s_.b1 * s_.m[i] + (1 - s_.b1) * g; s_.v[i] = s_.b2 * s_.v[i] + (1 - s_.b2) * g * g
            p -= lr * (s_.m[i] / (1 - s_.b1 ** s_.t)) / (np.sqrt(s_.v[i] / (1 - s_.b2 ** s_.t)) + 1e-8)   # ponytail: Adam, not LARS (LARS matters at batch >= 4096)
        return math.sqrt(gn)


# ---------------------------------------------------------------- features and linear probe
def recalibrate_bn(model, xtr_u8, rng, nb=8, bs=256):
    """Set BN running stats to the exact average of batch stats over nb clean (un-augmented) batches, so eval features see test-time data."""
    bns = [l for l in model.enc.layers if isinstance(l, BN)]
    mu = [0 * b.rm for b in bns]; var = [0 * b.rv for b in bns]
    for _ in range(nb):
        x = prep(xtr_u8[rng.choice(len(xtr_u8), bs, replace=False)]); j = 0
        for l in model.enc.layers:
            if isinstance(l, BN): mu[j] = mu[j] + x.mean((0, 2, 3)) / nb; var[j] = var[j] + x.var((0, 2, 3)) / nb; j += 1
            x = l.forward(x, True)
    for b, m_, v_ in zip(bns, mu, var): b.rm[:], b.rv[:] = m_, v_   # forward(train=True) nudged rm/rv; overwrite


def features(model, xu8, bs=500):
    H, Z = [], []
    for i in range(0, len(xu8), bs):
        h, z = model.forward(prep(xu8[i:i + bs]), False); H.append(h.copy()); Z.append(z.copy())
    return np.concatenate(H), np.concatenate(Z)


def linear_probe(ftr, ytr, fte, yte, epochs=300, lr=0.05, l2=1e-4):
    """Multinomial logistic regression on standardised frozen features, full-batch Adam. Returns test acc, train acc."""
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6; a, b = (ftr - mu) / sd, (fte - mu) / sd
    W = np.zeros((a.shape[1], 10), np.float32); c = np.zeros(10, np.float32)
    P = [W, c]; m = [np.zeros_like(q) for q in P]; v = [np.zeros_like(q) for q in P]; Y = np.eye(10, dtype=np.float32)[ytr]
    for t in range(1, epochs + 1):
        lg = a @ W + c; lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
        d = (p - Y) / len(a); g = [a.T @ d + l2 * W, d.sum(0)]
        for i, q in enumerate(P):
            m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] ** 2
            q -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return float(((b @ W + c).argmax(1) == yte).mean()), float(((a @ W + c).argmax(1) == ytr).mean())
