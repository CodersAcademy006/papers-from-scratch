"""Cho et al. 2014 RNN encoder-decoder with the gated hidden unit (GRU), numpy, batched, manual BPTT.
Follows Appendix A literally:
  encoder  h~ = tanh(W e(x) + U (r * h_prev))            <- reset gate BEFORE the U matmul
  decoder  h~ = tanh(W' e(y) + r * (U' h_prev) + C c)    <- reset gate AFTER the U' matmul (different on purpose, as printed)
  both     h = z * h_prev + (1 - z) * h~
  c = tanh(V h_N), h'_0 = tanh(V0 c), output = maxout(Oh h' + Oy e(y_prev) + Oc c) then G = Gl Gr, softmax.
No biases (paper omits them). ponytail: Gl*Gr low-rank kept, maxout pool=2 as in paper."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))


def init(Vs, Vt, E, H, Ds, Dl, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed)
    u = lambda *s: (r.standard_normal(s) * 0.05).astype(dtype)
    orth = lambda n: np.linalg.qr(r.standard_normal((n, n)))[0].astype(dtype)  # paper: recurrent weights orthogonal
    p = {"Es": u(Vs, E), "Et": u(Vt, E), "V": u(H, H), "V0": u(H, H)}
    for g in "rzh":
        p["W" + g] = u(E, H); p["U" + g] = orth(H)             # encoder
        p["Wd" + g] = u(E, H); p["Ud" + g] = orth(H); p["C" + g] = u(H, H)  # decoder
    p.update(Oh=u(H, 2 * Ds), Oy=u(E, 2 * Ds), Oc=u(H, 2 * Ds), Gr=u(Ds, Dl), Gl=u(Dl, Vt))
    return p


def encode(p, src, smask, cache):
    B, T = src.shape; H = p["V"].shape[0]; h = np.zeros((B, H), p["V"].dtype)
    for t in range(T):
        x = p["Es"][src[:, t]]; m = smask[:, t, None]
        r = sig(x @ p["Wr"] + h @ p["Ur"]); z = sig(x @ p["Wz"] + h @ p["Uz"])
        ht = np.tanh(x @ p["Wh"] + (r * h) @ p["Uh"]); hn = z * h + (1 - z) * ht
        cache.append((x, m, h, r, z, ht)); h = m * hn + (1 - m) * h
    c = np.tanh(h @ p["V"]); return h, c


def decode(p, c, tin, cache):
    """tin: (B,T) previous-word ids (0th = <s> handled as zero embedding via flag). Returns logits list of (B,K)."""
    B, T = tin.shape; h = np.tanh(c @ p["V0"]); h0 = h; outs = []
    for t in range(T):
        y = p["Et"][tin[:, t]] if t > 0 else np.zeros((B, p["Et"].shape[1]), c.dtype)
        r = sig(y @ p["Wdr"] + h @ p["Udr"] + c @ p["Cr"]); z = sig(y @ p["Wdz"] + h @ p["Udz"] + c @ p["Cz"])
        hu = h @ p["Udh"]; ht = np.tanh(y @ p["Wdh"] + r * hu + c @ p["Ch"]); hn = z * h + (1 - z) * ht
        sp = hn @ p["Oh"] + y @ p["Oy"] + c @ p["Oc"]; sp2 = sp.reshape(B, -1, 2); s = sp2.max(2)
        l = s @ p["Gr"]; logits = l @ p["Gl"]
        cache.append((y, h, r, z, hu, ht, hn, sp2, s, l)); outs.append(logits); h = hn
    return h0, outs


def loss_grads(p, src, smask, tin, tout, tmask, want_grads=True):
    """Mean NLL per target token. tin[:,0] is ignored (zero embedding), tin[:,t]=tout[:,t-1]."""
    ec, dc_ = [], []
    hN, c = encode(p, src, smask, ec); h0, outs = decode(p, c, tin, dc_)
    n = tmask.sum(); L = 0.0; dl_list = []
    for t, lg in enumerate(outs):
        lg = lg - lg.max(1, keepdims=True); pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        idx = tout[:, t]; m = tmask[:, t]; L -= (np.log(pr[np.arange(len(idx)), idx] + 1e-30) * m).sum()
        d = pr; d[np.arange(len(idx)), idx] -= 1; dl_list.append(d * m[:, None] / n)
    L /= n
    if not want_grads: return L, None
    G = {k: np.zeros_like(v) for k, v in p.items()}; B, T = tin.shape; H = c.shape[1]
    dh = np.zeros((B, H), c.dtype); dc = np.zeros_like(c)
    for t in range(T - 1, -1, -1):
        y, h, r, z, hu, ht, hn, sp2, s, l = dc_[t]; dlog = dl_list[t]
        G["Gl"] += l.T @ dlog; dl = dlog @ p["Gl"].T
        G["Gr"] += s.T @ dl; ds = dl @ p["Gr"].T
        dsp = np.zeros_like(sp2); np.put_along_axis(dsp, sp2.argmax(2)[..., None], ds[..., None], 2); dsp = dsp.reshape(B, -1)
        G["Oh"] += hn.T @ dsp; G["Oy"] += y.T @ dsp; G["Oc"] += c.T @ dsp
        dhn = dh + dsp @ p["Oh"].T; dyv = dsp @ p["Oy"].T; dc += dsp @ p["Oc"].T
        dz = dhn * (h - ht); dht = dhn * (1 - z); dhp = dhn * z
        da = dht * (1 - ht ** 2); dr = da * hu; dhu = da * r
        G["Wdh"] += y.T @ da; G["Ch"] += c.T @ da; dyv += da @ p["Wdh"].T; dc += da @ p["Ch"].T
        G["Udh"] += h.T @ dhu; dhp += dhu @ p["Udh"].T
        for g, dg, sf in (("r", dr, r), ("z", dz, z)):
            dp = dg * sf * (1 - sf)
            G["Wd" + g] += y.T @ dp; G["Ud" + g] += h.T @ dp; G["C" + g] += c.T @ dp
            dyv += dp @ p["Wd" + g].T; dhp += dp @ p["Ud" + g].T; dc += dp @ p["C" + g].T
        if t > 0: np.add.at(G["Et"], tin[:, t], dyv)
        dh = dhp
    d0 = dh * (1 - h0 ** 2); G["V0"] += c.T @ d0; dc += d0 @ p["V0"].T
    dpre = dc * (1 - c ** 2); G["V"] += hN.T @ dpre; dh = dpre @ p["V"].T
    for t in range(src.shape[1] - 1, -1, -1):
        x, m, h, r, z, ht = ec[t]; dhn = m * dh; dhp = (1 - m) * dh
        dz = dhn * (h - ht); dht = dhn * (1 - z); dhp = dhp + dhn * z
        da = dht * (1 - ht ** 2); G["Wh"] += x.T @ da; dx = da @ p["Wh"].T
        drh = da @ p["Uh"].T; G["Uh"] += (r * h).T @ da; dr = drh * h; dhp += drh * r
        for g, dg, sf in (("r", dr, r), ("z", dz, z)):
            dp = dg * sf * (1 - sf)
            G["W" + g] += x.T @ dp; G["U" + g] += h.T @ dp; dx += dp @ p["W" + g].T; dhp += dp @ p["U" + g].T
        dh = dhp; np.add.at(G["Es"], src[:, t], dx)
    return L, G


def greedy(p, src, smask, eos, maxlen=14):
    ec = []; hN, c = encode(p, src, smask, ec); B = len(src)
    h = np.tanh(c @ p["V0"]); y = np.zeros((B, p["Et"].shape[1]), c.dtype); out = np.zeros((B, maxlen), int); done = np.zeros(B, bool)
    for t in range(maxlen):
        r = sig(y @ p["Wdr"] + h @ p["Udr"] + c @ p["Cr"]); z = sig(y @ p["Wdz"] + h @ p["Udz"] + c @ p["Cz"])
        ht = np.tanh(y @ p["Wdh"] + r * (h @ p["Udh"]) + c @ p["Ch"]); hn = z * h + (1 - z) * ht
        s = (hn @ p["Oh"] + y @ p["Oy"] + c @ p["Oc"]).reshape(B, -1, 2).max(2)
        w = (s @ p["Gr"] @ p["Gl"]).argmax(1); out[:, t] = np.where(done, 0, w); done |= w == eos
        y = p["Et"][w]; h = hn
        if done.all(): break
    return out
