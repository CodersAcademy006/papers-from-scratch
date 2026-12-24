"""Bahdanau et al. 2014 RNNsearch in numpy, batched, manual backprop. Appendix A literally:
  encoder  BiGRU, annotation h_j = [fwd_j ; bwd_j];  h~ = tanh(W E x + U (r * h_prev)),  h = (1-z) h_prev + z h~
  attention e_ij = v^T tanh(Wa s_{i-1} + Ua h_j),  alpha = softmax_j(e_ij),  c_i = sum_j alpha_ij h_j
  decoder  s_i = (1-z) s_{i-1} + z s~,  s~ = tanh(W E y_{i-1} + U (r * s_{i-1}) + C c_i), gates also see c_i
  output   t~ = Uo s_{i-1} + Vo E y_{i-1} + Co c_i, maxout pool 2, then Wo = Gl Gr (low rank), softmax
  init     s_0 = tanh(Ws h_back_1)
No biases (paper omits them). Note: z gates the NEW state here (opposite of the 15 GRU decoder)."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))


def init(Vs, Vt, E, He, Hd, A, Ds, Dl, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed); u = lambda *s: (r.standard_normal(s) * 0.05).astype(dtype)
    orth = lambda n: np.linalg.qr(r.standard_normal((n, n)))[0].astype(dtype)
    p = {"Es": u(Vs, E), "Et": u(Vt, E), "Ws": u(He, Hd), "Wa": u(Hd, A), "Ua": u(2 * He, A), "va": u(A)}
    for d in "fb":
        for g in "rzh": p[f"W{d}{g}"] = u(E, He); p[f"U{d}{g}"] = orth(He)
    for g in "rzh": p["Wd" + g] = u(E, Hd); p["Ud" + g] = orth(Hd); p["C" + g] = u(2 * He, Hd)
    p.update(Uo=u(Hd, 2 * Ds), Vo=u(E, 2 * Ds), Co=u(2 * He, 2 * Ds), Gr=u(Ds, Dl), Gl=u(Dl, Vt))
    return p


def gru_enc(p, d, X, mask, rev):
    """one direction. X (B,T,E), mask (B,T). returns H (B,T,He) (zero at pads) and cache."""
    B, T, _ = X.shape; He = p[f"U{d}r"].shape[0]; h = np.zeros((B, He), X.dtype); H = np.zeros((B, T, He), X.dtype); cache = [None] * T
    for t in (range(T - 1, -1, -1) if rev else range(T)):
        x = X[:, t]; m = mask[:, t, None]
        r = sig(x @ p[f"W{d}r"] + h @ p[f"U{d}r"]); z = sig(x @ p[f"W{d}z"] + h @ p[f"U{d}z"])
        ht = np.tanh(x @ p[f"W{d}h"] + (r * h) @ p[f"U{d}h"]); hn = (1 - z) * h + z * ht
        cache[t] = (x, m, h, r, z, ht); h = m * hn + (1 - m) * h; H[:, t] = h * m
    return H, h, cache


def gru_enc_back(p, d, G, cache, dH, rev):
    T = len(cache); dh = np.zeros_like(dH[:, 0]); dX = np.zeros((dH.shape[0], T, p["Es"].shape[1]), dH.dtype)
    for t in (range(T) if rev else range(T - 1, -1, -1)):
        x, m, h, r, z, ht = cache[t]; dh = dh + dH[:, t] * m   # H[:,t] = h_new*m
        dhn = m * dh; dhp = (1 - m) * dh
        dz = dhn * (ht - h); dht = dhn * z; dhp = dhp + dhn * (1 - z)
        da = dht * (1 - ht ** 2); G[f"W{d}h"] += x.T @ da; dx = da @ p[f"W{d}h"].T
        drh = da @ p[f"U{d}h"].T; G[f"U{d}h"] += (r * h).T @ da; dr = drh * h; dhp += drh * r
        for g, dg, sf in (("r", dr, r), ("z", dz, z)):
            dp = dg * sf * (1 - sf); G[f"W{d}{g}"] += x.T @ dp; G[f"U{d}{g}"] += h.T @ dp
            dx += dp @ p[f"W{d}{g}"].T; dhp += dp @ p[f"U{d}{g}"].T
        dh = dhp; dX[:, t] = dx
    return dX


def encode(p, src, smask):
    X = p["Es"][src]; Hf, _, cf = gru_enc(p, "f", X, smask, False); Hb, hb1, cb = gru_enc(p, "b", X, smask, True)
    return np.concatenate([Hf, Hb], 2), hb1, (cf, cb)


def attend(p, s, H, Uah, smask):
    th = np.tanh((s @ p["Wa"])[:, None] + Uah); e = th @ p["va"]
    e = np.where(smask > 0, e, -1e30); e = e - e.max(1, keepdims=True); al = np.exp(e); al /= al.sum(1, keepdims=True)
    return th, al, np.einsum("bj,bjd->bd", al, H)


def loss_grads(p, src, smask, tin, tout, tmask, want_grads=True):
    B, Ts = src.shape; T = tin.shape[1]; He = p["Ufr"].shape[0]; Hd = p["Udr"].shape[0]
    H, hb1, (cf, cb) = encode(p, src, smask); Uah = H @ p["Ua"]
    s = np.tanh(hb1 @ p["Ws"]); s0 = s; cache = []; outs = []
    for t in range(T):
        y = p["Et"][tin[:, t]] if t > 0 else np.zeros((B, p["Et"].shape[1]), H.dtype)
        th, al, c = attend(p, s, H, Uah, smask)
        r = sig(y @ p["Wdr"] + s @ p["Udr"] + c @ p["Cr"]); z = sig(y @ p["Wdz"] + s @ p["Udz"] + c @ p["Cz"])
        st = np.tanh(y @ p["Wdh"] + (r * s) @ p["Udh"] + c @ p["Ch"]); sn = (1 - z) * s + z * st
        sp2 = (s @ p["Uo"] + y @ p["Vo"] + c @ p["Co"]).reshape(B, -1, 2); m = sp2.max(2); l = m @ p["Gr"]
        cache.append((y, s, th, al, c, r, z, st, sp2, m, l)); outs.append(l @ p["Gl"]); s = sn
    n = tmask.sum(); L = 0.0; dls = []
    for t, lg in enumerate(outs):
        lg = lg - lg.max(1, keepdims=True); pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        idx = tout[:, t]; mk = tmask[:, t]; L -= (np.log(pr[np.arange(B), idx] + 1e-30) * mk).sum()
        pr[np.arange(B), idx] -= 1; dls.append(pr * mk[:, None] / n)
    L /= n
    if not want_grads: return L, None
    G = {k: np.zeros_like(v) for k, v in p.items()}; ds = np.zeros((B, Hd), H.dtype); dH = np.zeros_like(H); dUah = np.zeros_like(Uah)
    for t in range(T - 1, -1, -1):
        y, s, th, al, c, r, z, st, sp2, m, l = cache[t]; dlog = dls[t]
        G["Gl"] += l.T @ dlog; dl = dlog @ p["Gl"].T; G["Gr"] += m.T @ dl; dm = dl @ p["Gr"].T
        dsp = np.zeros_like(sp2); np.put_along_axis(dsp, sp2.argmax(2)[..., None], dm[..., None], 2); dsp = dsp.reshape(B, -1)
        G["Uo"] += s.T @ dsp; G["Vo"] += y.T @ dsp; G["Co"] += c.T @ dsp
        dsn = ds; ds = dsp @ p["Uo"].T; dy = dsp @ p["Vo"].T; dc = dsp @ p["Co"].T
        dz = dsn * (st - s); dst = dsn * z; ds = ds + dsn * (1 - z)
        da = dst * (1 - st ** 2); G["Wdh"] += y.T @ da; G["Ch"] += c.T @ da; dy += da @ p["Wdh"].T; dc += da @ p["Ch"].T
        drs = da @ p["Udh"].T; G["Udh"] += (r * s).T @ da; dr = drs * s; ds += drs * r
        for g, dg, sf in (("r", dr, r), ("z", dz, z)):
            dp = dg * sf * (1 - sf); G["Wd" + g] += y.T @ dp; G["Ud" + g] += s.T @ dp; G["C" + g] += c.T @ dp
            dy += dp @ p["Wd" + g].T; ds += dp @ p["Ud" + g].T; dc += dp @ p["C" + g].T
        if t > 0: np.add.at(G["Et"], tin[:, t], dy)
        # attention backward
        dal = np.einsum("bd,bjd->bj", dc, H); dH += al[:, :, None] * dc[:, None, :]
        de = al * (dal - (al * dal).sum(1, keepdims=True))
        G["va"] += np.einsum("bj,bja->a", de, th); dpre = de[:, :, None] * p["va"] * (1 - th ** 2)
        dap = dpre.sum(1); G["Wa"] += s.T @ dap; ds += dap @ p["Wa"].T; dUah += dpre
    Hf2 = H.reshape(B * Ts, -1); G["Ua"] += Hf2.T @ dUah.reshape(B * Ts, -1); dH += dUah @ p["Ua"].T
    d0 = ds * (1 - s0 ** 2); G["Ws"] += hb1.T @ d0
    # hb1 is the final backward state, equal to Hb[:,0] for every row (mask holds state, pads are at the end)
    dH[:, 0, He:] += d0 @ p["Ws"].T
    dXf = gru_enc_back(p, "f", G, cf, dH[:, :, :He], False); dXb = gru_enc_back(p, "b", G, cb, dH[:, :, He:], True)
    np.add.at(G["Es"], src, dXf + dXb)
    return L, G


def greedy(p, src, smask, eos, maxlen=14):
    B = len(src); H, hb1, _ = encode(p, src, smask); Uah = H @ p["Ua"]; s = np.tanh(hb1 @ p["Ws"])
    y = np.zeros((B, p["Et"].shape[1]), H.dtype); out = np.zeros((B, maxlen), int); done = np.zeros(B, bool); als = np.zeros((B, maxlen, src.shape[1]))
    for t in range(maxlen):
        th, al, c = attend(p, s, H, Uah, smask)
        r = sig(y @ p["Wdr"] + s @ p["Udr"] + c @ p["Cr"]); z = sig(y @ p["Wdz"] + s @ p["Udz"] + c @ p["Cz"])
        st = np.tanh(y @ p["Wdh"] + (r * s) @ p["Udh"] + c @ p["Ch"]); sn = (1 - z) * s + z * st
        m = (s @ p["Uo"] + y @ p["Vo"] + c @ p["Co"]).reshape(B, -1, 2).max(2)
        w = (m @ p["Gr"] @ p["Gl"]).argmax(1); out[:, t] = np.where(done, 0, w); als[:, t] = al; done |= w == eos
        y = p["Et"][w]; s = sn
        if done.all(): break
    return out, als
