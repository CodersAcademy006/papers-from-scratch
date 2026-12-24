"""Sparsely-gated MoE layer (Shazeer et al. 2017) + GRU-MoE-GRU language model, numpy only, manual backprop.
Gating (Eq 3-5): H(x) = x Wg + N(0,1) * softplus(x Wn);  G(x) = softmax(KeepTopK(H(x), k)).
Losses (Appendix A): importance = CV^2 of sum_x G(x);  load = CV^2 of sum_x P(x,i), P = Phi((x Wg_i - kth_excl) / softplus(x Wn_i)).
The threshold kth_excl is one of the H(x) entries, so its gradient flows into H (full gradient, matches finite differences).
ponytail: normal CDF uses stdlib math.erf per element (numpy has no erf); ceiling is ~10 ms per 40k-element call."""
import math
import numpy as np

_erf = np.vectorize(math.erf, otypes=[float])
Phi = lambda u: 0.5 * (1 + _erf(u / math.sqrt(2)))
pdf = lambda u: np.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)
sig = lambda x: 0.5 * (1 + np.tanh(0.5 * x))
softplus = lambda x: np.logaddexp(0, x)
cv2 = lambda v: len(v) * (v ** 2).sum() / v.sum() ** 2 - 1  # population CV^2


def dcv2(v):  # d cv2 / d v
    n, s1, s2 = len(v), v.sum(), (v ** 2).sum(); return n * (2 * v / s1 ** 2 - 2 * s2 / s1 ** 3)


# ---------------------------------------------------------------- MoE layer
def moe_init(rng, d, n, hid, dtype=np.float64):
    u = lambda *s, sc: (rng.standard_normal(s) * sc).astype(dtype)
    P = dict(W1=u(n, d, hid, sc=d ** -.5), b1=np.zeros((n, hid), dtype), W2=u(n, hid, d, sc=hid ** -.5), b2=np.zeros((n, d), dtype))
    if n > 1: P.update(Wg=u(d, n, sc=0.01), Wn=np.zeros((d, n), dtype))  # paper: gate weights start (near) zero
    return P


def moe_forward(P, x, k, noise=None, gate_scale=1.0):
    """x (N,d). noise (N,n) standard normal for training, None for eval. Returns y, cache, aux(importance, load, gates)."""
    n = P["W1"].shape[0]; N = len(x); y = np.zeros_like(x); c = dict(x=x, k=k, n=n, noise=noise)
    if n == 1:  # dense baseline: one FFN, no gate
        a = x @ P["W1"][0] + P["b1"][0]; h = np.maximum(a, 0); c.update(a=a, h=h); return h @ P["W2"][0] + P["b2"][0], c, None
    clean = x @ P["Wg"]; raw = x @ P["Wn"]; std = softplus(raw)
    H = clean + noise * std if noise is not None else clean
    order = np.argsort(-H, 1); top = order[:, :k]; rows = np.arange(N)[:, None]
    tv = H[rows, top]; e = np.exp(tv - tv.max(1, keepdims=True)); g = e / e.sum(1, keepdims=True)
    G = np.zeros((N, n), x.dtype); G[rows, top] = g; inK = np.zeros((N, n), bool); inK[rows, top] = True
    ex = []
    for i in range(n):
        idx = np.nonzero(inK[:, i])[0]
        if len(idx) == 0: ex.append(None); continue
        xi = x[idx]; a = xi @ P["W1"][i] + P["b1"][i]; h = np.maximum(a, 0); o = h @ P["W2"][i] + P["b2"][i]
        y[idx] += G[idx, i, None] * o; ex.append((idx, xi, a, h, o))
    imp = G.sum(0); aux = dict(importance=imp, gates=G, inK=inK); c.update(clean=clean, raw=raw, std=std, H=H, order=order, top=top, g=g, G=G, inK=inK, ex=ex)
    if noise is not None:  # smooth load estimator
        tk, tk1 = H[np.arange(N), order[:, k - 1]], H[np.arange(N), order[:, k]]
        thr = np.where(inK, tk1[:, None], tk[:, None]); u = (clean - thr) / std; Pxi = Phi(u)
        c.update(u=u, tk_idx=order[:, k - 1], tk1_idx=order[:, k]); aux["load"] = Pxi.sum(0)
    return y, c, aux


def moe_backward(P, c, dy, w_imp=0.0, w_load=0.0, drop_thr_grad=False):
    """Returns (grads, dx). Aux-loss terms w_imp*CV^2(importance) + w_load*CV^2(load) are included in the gradient.
    drop_thr_grad=True is a deliberate bug (negative control for the gradcheck)."""
    x, n, k = c["x"], c["n"], c["k"]; Gr = {kk: np.zeros_like(v) for kk, v in P.items()}; dx = np.zeros_like(x)
    if n == 1:
        dh = (dy @ P["W2"][0].T) * (c["a"] > 0); Gr["W2"][0] = c["h"].T @ dy; Gr["b2"][0] = dy.sum(0)
        Gr["W1"][0] = x.T @ dh; Gr["b1"][0] = dh.sum(0); return Gr, dh @ P["W1"][0].T
    N = len(x); dG = np.zeros((N, n), x.dtype)
    for i, t in enumerate(c["ex"]):
        if t is None: continue
        idx, xi, a, h, o = t; gi = c["G"][idx, i, None]; do = gi * dy[idx]; dG[idx, i] = (dy[idx] * o).sum(1)
        Gr["W2"][i] = h.T @ do; Gr["b2"][i] = do.sum(0); dh = (do @ P["W2"][i].T) * (a > 0)
        Gr["W1"][i] = xi.T @ dh; Gr["b1"][i] = dh.sum(0); dx[idx] += dh @ P["W1"][i].T
    if w_imp: dG += w_imp * dcv2(c["G"].sum(0))[None, :]
    rows = np.arange(N)[:, None]; g = c["g"]; dg = dG[rows, c["top"]]
    dtv = g * (dg - (g * dg).sum(1, keepdims=True)); dH = np.zeros((N, n), x.dtype); dH[rows, c["top"]] = dtv
    dclean = np.zeros_like(dH); dstd = np.zeros_like(dH)
    if w_load and c["noise"] is not None:
        Ld = Phi(c["u"]).sum(0); dP = w_load * dcv2(Ld)[None, :] * pdf(c["u"]) / c["std"]  # d loss / d u, scaled by 1/std
        dclean += dP; dstd += -dP * c["u"]
        if not drop_thr_grad:
            dthr = -dP; inK = c["inK"]; r = np.arange(N)
            np.add.at(dH, (r, c["tk1_idx"]), (dthr * inK).sum(1)); np.add.at(dH, (r, c["tk_idx"]), (dthr * ~inK).sum(1))
    dclean += dH
    if c["noise"] is not None: dstd += dH * c["noise"]
    draw = dstd * sig(c["raw"])
    Gr["Wg"] = x.T @ dclean; Gr["Wn"] = x.T @ draw; dx += dclean @ P["Wg"].T + draw @ P["Wn"].T
    return Gr, dx


# ---------------------------------------------------------------- GRU (PyTorch-style gates r,z,n)
def gru_init(rng, din, H, dtype=np.float64):
    return dict(Wx=(rng.standard_normal((din, 3 * H)) * din ** -.5).astype(dtype), Wh=np.concatenate([np.linalg.qr(rng.standard_normal((H, H)))[0] for _ in range(3)], 1).astype(dtype), b=np.zeros(3 * H, dtype))


def gru_forward(P, x):
    B, T, _ = x.shape; H = P["Wh"].shape[0]; h = np.zeros((B, H), x.dtype); gx = x @ P["Wx"] + P["b"]; out = np.zeros((B, T, H), x.dtype); cs = []
    for t in range(T):
        gh = h @ P["Wh"]; r = sig(gx[:, t, :H] + gh[:, :H]); z = sig(gx[:, t, H:2 * H] + gh[:, H:2 * H])
        nn = np.tanh(gx[:, t, 2 * H:] + r * gh[:, 2 * H:]); hn = (1 - z) * nn + z * h; cs.append((h, r, z, nn, gh[:, 2 * H:])); out[:, t] = hn; h = hn
    return out, (x, cs)


def gru_backward(P, cache, dout):
    x, cs = cache; B, T, _ = x.shape; H = P["Wh"].shape[0]; dgx = np.zeros((B, T, 3 * H), x.dtype); dgh_all = np.zeros_like(dgx); dh = np.zeros((B, H), x.dtype)
    for t in range(T - 1, -1, -1):
        h, r, z, nn, ghn = cs[t]; dh = dh + dout[:, t]; dn = dh * (1 - z) * (1 - nn ** 2); dz = dh * (h - nn) * z * (1 - z); dr = dn * ghn * r * (1 - r)
        dgx[:, t] = np.concatenate([dr, dz, dn], 1); dgh = np.concatenate([dr, dz, dn * r], 1); dgh_all[:, t] = dgh
        dh = dh * z + dgh @ P["Wh"].T
    hs = np.stack([c[0] for c in cs], 1)
    G = dict(Wx=x.reshape(-1, x.shape[2]).T @ dgx.reshape(-1, 3 * H), Wh=hs.reshape(-1, H).T @ dgh_all.reshape(-1, 3 * H), b=dgx.sum((0, 1)))
    return G, dgx @ P["Wx"].T


# ---------------------------------------------------------------- language model: emb -> GRU -> (+MoE) -> GRU -> softmax
def lm_init(V, d, n, hid, seed=0, dtype=np.float64):
    r = np.random.default_rng(seed)
    P = dict(E=(r.standard_normal((V, d)) * 0.1).astype(dtype), Wo=(r.standard_normal((d, V)) * d ** -.5).astype(dtype), bo=np.zeros(V, dtype))
    for kk, v in gru_init(r, d, d, dtype).items(): P["g1_" + kk] = v
    for kk, v in gru_init(r, d, d, dtype).items(): P["g2_" + kk] = v
    for kk, v in moe_init(r, d, n, hid, dtype).items(): P["m_" + kk] = v
    return P


sub = lambda P, pre: {k[len(pre):]: v for k, v in P.items() if k.startswith(pre)}


def lm_loss(P, ids, tgt, mask, k, noise_rng=None, w_imp=0.0, w_load=0.0, want_grads=True, noise=None, drop_thr_grad=False):
    """ids,tgt (B,T) ints, mask (B,T) float (1 = real token). Returns total, stats, grads. noise may be given explicitly (gradcheck)."""
    B, T = ids.shape; m = mask > 0; x = P["E"][ids]; h1, c1 = gru_forward(sub(P, "g1_"), x)
    flat = h1[m]; n = P["m_W1"].shape[0]
    if noise is None and noise_rng is not None and n > 1: noise = noise_rng.standard_normal((len(flat), n))
    ym, cm, aux = moe_forward(sub(P, "m_"), flat, k, noise); h2 = h1.copy(); h2[m] += ym
    h3, c3 = gru_forward(sub(P, "g2_"), h2); lg = h3 @ P["Wo"] + P["bo"]; lg -= lg.max(2, keepdims=True); pr = np.exp(lg); pr /= pr.sum(2, keepdims=True)
    cnt = m.sum(); nll = -np.log(pr[np.arange(B)[:, None], np.arange(T)[None], tgt] + 1e-300); ce = (nll * m).sum() / cnt
    li = lo = 0.0
    if aux is not None:
        if w_imp: li = w_imp * cv2(aux["importance"])
        if w_load and "load" in aux: lo = w_load * cv2(aux["load"])
    st = dict(ce=ce, imp_loss=li, load_loss=lo, aux=aux, nll_sum=(nll * m).sum(), cnt=cnt)
    if not want_grads: return ce + li + lo, st, None
    dl = pr; dl[np.arange(B)[:, None], np.arange(T)[None], tgt] -= 1; dl *= (m / cnt)[:, :, None]
    G = {"Wo": h3.reshape(-1, h3.shape[2]).T @ dl.reshape(-1, dl.shape[2]), "bo": dl.sum((0, 1))}
    g2, dh2 = gru_backward(sub(P, "g2_"), c3, dl @ P["Wo"].T); G.update({"g2_" + kk: v for kk, v in g2.items()})
    gm, dflat = moe_backward(sub(P, "m_"), cm, dh2[m], w_imp, w_load, drop_thr_grad); G.update({"m_" + kk: v for kk, v in gm.items()})
    dh1 = dh2.copy(); dh1[m] += dflat; g1, dx = gru_backward(sub(P, "g1_"), c1, dh1); G.update({"g1_" + kk: v for kk, v in g1.items()})
    dE = np.zeros_like(P["E"]); np.add.at(dE, ids, dx); G["E"] = dE
    for kk in P:
        if kk not in G: G[kk] = np.zeros_like(P[kk])
    return ce + li + lo, st, G
