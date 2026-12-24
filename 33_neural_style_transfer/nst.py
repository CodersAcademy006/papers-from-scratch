"""Neural style transfer (Gatys, Ecker, Bethge 2015), numpy.

Loss (paper Eqs. 1-5):
  L_content = 1/2 sum (F - P)^2                       at one layer (conv4_2)
  E_l       = 1/(4 N^2 M^2) sum (G - A)^2             G = F^T F over positions (Gram)
  L_style   = sum_l w_l E_l, w_l = 1/5 on conv1_1..conv5_1
  L_total   = alpha L_content + beta L_style
Hand-written gradient wrt the image goes through vgg.VGG.backward.
"""
import os, time, json
import numpy as np
from PIL import Image
import vgg

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "images")
STYLE_LAYERS = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]
CONTENT_LAYER = "conv4_2"

# public-domain images (Wikimedia Commons), URL used only if the local copy is missing
SOURCES = {
    "eiffel.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a8/Tour_Eiffel_Wikimedia_Commons.jpg/960px-Tour_Eiffel_Wikimedia_Commons.jpg",
    "starry_night.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/960px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
    "great_wave.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0d/Great_Wave_off_Kanagawa2.jpg/960px-Great_Wave_off_Kanagawa2.jpg",
}
# square crop (fraction of the shorter side offset along the long side) so the tower is centred
CROP_TOP = {"eiffel.jpg": 0.17}


def load_image(name, size):
    """-> (size,size,3) uint8 RGB: crop square, resize."""
    import urllib.request
    p = os.path.join(IMG, name)
    if not os.path.exists(p):
        os.makedirs(IMG, exist_ok=True)
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "papers-from-scratch-research/1.0 (educational)"})
        with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
            f.write(r.read())
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = min(w, h)
    if h >= w:
        y0 = int(CROP_TOP.get(name, (1 - s / h) / 2) * h) if name in CROP_TOP else (h - s) // 2
        box = (0, y0, s, y0 + s)
    else:
        x0 = (w - s) // 2
        box = (x0, 0, x0 + s, s)
    return np.asarray(im.crop(box).resize((size, size), Image.LANCZOS))


def gram(F2):
    return F2.T @ F2  # F2: (M positions, N channels)


def content_loss_grad(F, P):
    d = F - P
    return 0.5 * np.sum(d * d), d


def style_loss_grad(F, A, bug=None):
    H, W, N = F.shape
    M = H * W
    F2 = F.reshape(M, N)
    G = gram(F2)
    d = G - A
    norm = N * N * M * M
    if bug == "wrong_norm":  # negative control: normalise with N*M instead of N^2 M^2
        norm = N * M
    E = np.sum(d * d) / (4.0 * norm)
    dF = (F2 @ d) / norm  # derived in JOURNAL: dE/dF = F (G - A) / (N^2 M^2)
    return E, dF.reshape(H, W, N)


class Problem:
    """Targets from the content and style images plus loss/grad of an image x."""

    def __init__(self, net, content_rgb, style_rgb, alpha=1.0, beta=1e3, content_layer=CONTENT_LAYER,
                 style_layers=STYLE_LAYERS, style_w=None, dtype=np.float32, bug=None):
        self.net, self.alpha, self.beta, self.bug = net, alpha, beta, bug
        self.cl, self.sl = content_layer, list(style_layers)
        self.sw = style_w or {l: 1.0 / len(self.sl) for l in self.sl}
        self.dtype = dtype
        self.taps = set(self.sl) | {self.cl}
        self.c0 = vgg.preprocess(content_rgb).astype(dtype)
        s0 = vgg.preprocess(style_rgb).astype(dtype)
        fc, _ = net.forward(self.c0, {self.cl})
        self.P = fc[self.cl].copy()
        fs, _ = net.forward(s0, set(self.sl))
        self.A = {l: gram(fs[l].reshape(-1, fs[l].shape[2])) for l in self.sl}

    def loss_grad(self, x, parts=False):
        feats, cache = self.net.forward(x, self.taps)
        dfe = {}
        Lc, dc = content_loss_grad(feats[self.cl], self.P)
        dfe[self.cl] = self.alpha * dc
        Ls, per = 0.0, {}
        for l in self.sl:
            E, dF = style_loss_grad(feats[l], self.A[l], self.bug)
            per[l] = E
            Ls += self.sw[l] * E
            dfe[l] = dfe[l] + self.beta * self.sw[l] * dF if l in dfe else self.beta * self.sw[l] * dF
        g = self.net.backward(dfe, cache)
        L = self.alpha * Lc + self.beta * Ls
        if parts:
            return L, g, {"content": Lc, "style": Ls, "per_layer": per}
        return L, g


# ---------------------------------------------------------------- optimisers
class LBFGS:
    """Two-loop L-BFGS with Armijo backtracking (ponytail: no strong-Wolfe zoom; history is reset on a failed search)."""

    def __init__(self, m=20):
        self.m, self.S, self.Y = m, [], []

    def direction(self, g):
        q = g.copy()
        al = []
        for s, y in zip(reversed(self.S), reversed(self.Y)):
            a = (s @ q) / (y @ s)
            al.append(a)
            q -= a * y
        if self.S:
            q *= (self.S[-1] @ self.Y[-1]) / (self.Y[-1] @ self.Y[-1])
        for (s, y), a in zip(zip(self.S, self.Y), reversed(al)):
            q += s * (a - (y @ q) / (y @ s))
        return -q

    def push(self, s, y):
        if s @ y > 1e-10 * np.sqrt((s @ s) * (y @ y)):  # curvature condition
            self.S.append(s); self.Y.append(y)
            if len(self.S) > self.m:
                self.S.pop(0); self.Y.pop(0)


def optimise(prob, x0, method="lbfgs", max_evals=200, lr=5.0, log=None, deadline=None, log_every=1):
    """Minimise prob.loss_grad over the image. One 'eval' = one forward+backward.
    log(row) is called per eval. Returns final image."""
    shape = x0.shape
    x = x0.astype(prob.dtype).ravel().copy()
    t0 = time.time()
    ev = 0
    last = {}

    def f(v):
        nonlocal ev, last
        te = time.time()
        L, g, parts = prob.loss_grad(v.reshape(shape), parts=True)
        ev += 1
        last = dict(parts=parts, t=time.time() - te)
        return float(L), g.ravel().astype(prob.dtype)

    def emit(L, g, xv, extra):
        if log is None or ev % log_every:
            return
        p = last["parts"]
        xv = xv.reshape(shape)
        rgbv = xv +vgg.BGR_MEAN.astype(prob.dtype)  # back to 0..255
        row = dict(eval=ev, loss=L, loss_content=float(prob.alpha * p["content"]), loss_style=float(prob.beta * p["style"]),
                   grad_norm=float(np.linalg.norm(g)), img_mean=float(xv.mean()), img_std=float(xv.std()),
                   img_absmax=float(np.abs(xv).max()), clip_frac=float(np.mean((rgbv < 0) | (rgbv > 255))),
                   eval_s=last["t"], elapsed_s=time.time() - t0, evals_per_s=ev / (time.time() - t0 + 1e-9),
                   pixels_per_s=ev * shape[0] * shape[1] / (time.time() - t0 + 1e-9))
        for l, e in p["per_layer"].items():
            row["style_" + l] = float(prob.beta * prob.sw[l] * e)
        row.update(extra)
        log(row, xv)

    if method == "lbfgs":
        opt = LBFGS()
        L, g = f(x)
        emit(L, g, x, dict(step=0.0, ls_tries=0, rel_change=0.0))
        while ev < max_evals:
            if deadline and time.time() > deadline:
                break
            d = opt.direction(g)
            gd = float(g @ d)
            if gd >= 0:  # not a descent direction: reset
                opt.S, opt.Y = [], []
                d, gd = -g, -float(g @ g)
            # steepest-descent step (first iteration / after a reset): move at most 5 intensity units per pixel RMS
            t = 5.0 * np.sqrt(g.size) / (np.linalg.norm(d) + 1e-12) if not opt.S else 1.0
            tries = 0
            while True:
                xn = x + t * d
                Ln, gn = f(xn)
                tries += 1
                if Ln <= L + 1e-4 * t * gd or tries >= 15 or ev >= max_evals:
                    break
                t *= 0.5
                if deadline and time.time() > deadline:
                    break
            if Ln > L:  # failed search: reset memory (steepest descent next); stop if that already was steepest descent
                if not opt.S:
                    break
                opt.S, opt.Y = [], []
                continue
            opt.push(xn - x, gn - g)
            rc = float(np.linalg.norm(xn - x) / (np.linalg.norm(x) + 1e-12))
            x, L, g = xn, Ln, gn
            emit(L, g, x, dict(step=float(t), ls_tries=tries, rel_change=rc))
    elif method == "adam":
        m = np.zeros_like(x); v = np.zeros_like(x)
        b1, b2 = 0.9, 0.999
        t = 0
        while ev < max_evals:
            if deadline and time.time() > deadline:
                break
            L, g = f(x)
            t += 1
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            step = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
            emit(L, g, x, dict(step=float(lr), ls_tries=1, rel_change=float(np.linalg.norm(step) / (np.linalg.norm(x) + 1e-12))))
            x = x - step
    else:
        raise ValueError(method)
    return x.reshape(shape)
