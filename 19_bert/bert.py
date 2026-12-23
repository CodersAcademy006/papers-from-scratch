"""BERT (Devlin et al. 2018) in numpy with hand-written backward. Bidirectional post-LN Transformer encoder, learned token+segment+position embeddings,
GELU FFN, MLM head (dense+GELU+LN, decoder tied to token embeddings, + bias) on masked positions only, NSP head (tanh pooler on [CLS] + 2-way linear)."""
import numpy as np
BUG = None  # negative controls for the gradcheck: "gelu" = wrong GELU derivative, "scale" = attention backward without 1/sqrt(d_k), "tie" = drops decoder-side grad of the tied embedding

def init(V, d=128, h=4, ff=512, L=4, maxlen=64, seed=0, dtype=np.float32, std=0.02):
    r = np.random.default_rng(seed); P = {}
    g = lambda *s: (r.standard_normal(s) * std).astype(dtype); z = lambda n: np.zeros(n, dtype); o = lambda n: np.ones(n, dtype)
    P["tok"] = g(V, d); P["seg"] = g(2, d); P["pos"] = g(maxlen, d); P["emb.ln.g"] = o(d); P["emb.ln.b"] = z(d)
    for l in range(L):
        n = f"l{l}"
        for w in "qkvo": P[f"{n}.W{w}"] = g(d, d); P[f"{n}.b{w}"] = z(d)
        P[f"{n}.ln1.g"] = o(d); P[f"{n}.ln1.b"] = z(d); P[f"{n}.W1"] = g(d, ff); P[f"{n}.b1"] = z(ff); P[f"{n}.W2"] = g(ff, d); P[f"{n}.b2"] = z(d)
        P[f"{n}.ln2.g"] = o(d); P[f"{n}.ln2.b"] = z(d)
    P["mlm.W"] = g(d, d); P["mlm.b"] = z(d); P["mlm.ln.g"] = o(d); P["mlm.ln.b"] = z(d); P["mlm.out_b"] = z(V)
    P["pool.W"] = g(d, d); P["pool.b"] = z(d); P["nsp.W"] = g(d, 2); P["nsp.b"] = z(2)
    return P

def drop(x, p, rng):
    if not p or rng is None: return x, None
    m = ((rng.random(x.shape) >= p) / (1 - p)).astype(x.dtype); return x * m, m
dback = lambda dy, m: dy if m is None else dy * m

def ln_f(x, g, b, eps=1e-12):
    xc = x - x.mean(-1, keepdims=True); inv = 1 / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps); xh = xc * inv
    return xh * g + b, (xh, inv, g)
def ln_b(dy, c, G, n):
    xh, inv, g = c; d = dy.shape[-1]
    G[n + ".g"] += (dy * xh).reshape(-1, d).sum(0); G[n + ".b"] += dy.reshape(-1, d).sum(0)
    dxh = dy * g; return inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))

_c = np.sqrt(2 / np.pi)
def gelu(x):  # tanh approximation, as in the released BERT code
    t = np.tanh(_c * (x + 0.044715 * x ** 3)); return 0.5 * x * (1 + t), t
def gelu_d(x, t):
    if BUG == "gelu": return 0.5 * (1 + t)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * _c * (1 + 3 * 0.044715 * x ** 2)

def mha_f(P, n, x, am, h):  # am: (B,T) 1 = real token. Keys that are padding are masked out.
    B, T, d = x.shape; dk = d // h
    sp = lambda t: t.reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    q, k, v = sp(x @ P[n + ".Wq"] + P[n + ".bq"]), sp(x @ P[n + ".Wk"] + P[n + ".bk"]), sp(x @ P[n + ".Wv"] + P[n + ".bv"])
    s = q @ k.transpose(0, 1, 3, 2) / (dk ** .5); s = np.where(am[:, None, None, :] > 0, s, -1e9)
    s = s - s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
    c = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
    return c @ P[n + ".Wo"] + P[n + ".bo"], (x, q, k, v, a, c)
def mha_b(dy, P, n, cache, G, h):
    x, q, k, v, a, c = cache; B, T, d = x.shape; dk = d // h; fl = lambda t: t.reshape(-1, d)
    G[n + ".Wo"] += fl(c).T @ fl(dy); G[n + ".bo"] += fl(dy).sum(0)
    dc = (dy @ P[n + ".Wo"].T).reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    da = dc @ v.transpose(0, 1, 3, 2); dv = a.transpose(0, 1, 3, 2) @ dc
    ds = a * (da - (da * a).sum(-1, keepdims=True))  # softmax backward; masked entries have a=0 so ds=0
    if BUG != "scale": ds = ds / (dk ** .5)
    dq = ds @ k; dkk = ds.transpose(0, 1, 3, 2) @ q
    mg = lambda t: t.transpose(0, 2, 1, 3).reshape(B, T, d)
    dq, dkk, dv = mg(dq), mg(dkk), mg(dv); dx = 0
    for w, dz in (("q", dq), ("k", dkk), ("v", dv)):
        G[f"{n}.W{w}"] += fl(x).T @ fl(dz); G[f"{n}.b{w}"] += fl(dz).sum(0); dx = dx + dz @ P[f"{n}.W{w}"].T
    return dx

def encode(P, cfg, ids, seg, am, rng):
    B, T = ids.shape; p = cfg["drop"]
    x = P["tok"][ids] + P["seg"][seg] + P["pos"][:T]
    x, cl = ln_f(x, P["emb.ln.g"], P["emb.ln.b"]); x, m0 = drop(x, p, rng); cs = []
    for l in range(cfg["L"]):
        n = f"l{l}"; a, ca = mha_f(P, n, x, am, cfg["h"]); a, ma = drop(a, p, rng); y, c1 = ln_f(x + a, P[n + ".ln1.g"], P[n + ".ln1.b"])
        z = y @ P[n + ".W1"] + P[n + ".b1"]; gz, t = gelu(z); f = gz @ P[n + ".W2"] + P[n + ".b2"]; f, mf = drop(f, p, rng)
        x, c2 = ln_f(y + f, P[n + ".ln2.g"], P[n + ".ln2.b"]); cs.append((ca, ma, c1, (y, z, t, gz), mf, c2))
    return x, (ids, seg, cl, m0, cs)
def encode_b(dx, P, cfg, cache, G):
    ids, seg, cl, m0, cs = cache; d = dx.shape[-1]; fl = lambda t: t.reshape(-1, d)
    for l in reversed(range(cfg["L"])):
        n = f"l{l}"; ca, ma, c1, (y, z, t, gz), mf, c2 = cs[l]; dz = ln_b(dx, c2, G, n + ".ln2"); df = dback(dz, mf); ff = gz.shape[-1]
        G[n + ".W2"] += gz.reshape(-1, ff).T @ fl(df); G[n + ".b2"] += fl(df).sum(0)
        dzz = (df @ P[n + ".W2"].T) * gelu_d(z, t)
        G[n + ".W1"] += fl(y).T @ dzz.reshape(-1, ff); G[n + ".b1"] += dzz.reshape(-1, ff).sum(0)
        dy = dz + dzz @ P[n + ".W1"].T; dz = ln_b(dy, c1, G, n + ".ln1"); dx = dz + mha_b(dback(dz, ma), P, n, ca, G, cfg["h"])
    dx = ln_b(dback(dx, m0), cl, G, "emb.ln"); B, T, _ = dx.shape
    np.add.at(G["tok"], ids, dx); np.add.at(G["seg"], seg, dx); G["pos"][:T] += dx.sum(0)

def loss_grads(P, cfg, bt, rng=None, grad=True, nsp=True):
    """bt = dict(ids, seg, am, mb, mp, ml, nl). Loss = mean CE over masked positions + (nsp) mean CE of the 2-way next-sentence label.
    Returns (loss, mlm_loss, nsp_loss, G, aux). aux has preds/accuracy numbers and the cache pieces the logger needs."""
    ids, seg, am, mb, mp, ml, nl = (bt[k] for k in ("ids", "seg", "am", "mb", "mp", "ml", "nl"))
    h, ce = encode(P, cfg, ids, seg, am, rng); hm = h[mb, mp]; N = len(ml); B = len(nl)
    zt = hm @ P["mlm.W"] + P["mlm.b"]; gt, tt = gelu(zt); y, cy = ln_f(gt, P["mlm.ln.g"], P["mlm.ln.b"])
    lg = y @ P["tok"].T + P["mlm.out_b"]; lg = lg - lg.max(-1, keepdims=True); pr = np.exp(lg); pr /= pr.sum(-1, keepdims=True)
    mlm = float(-np.log(pr[np.arange(N), ml] + 1e-30).mean())
    C = h[:, 0]; pl = np.tanh(C @ P["pool.W"] + P["pool.b"]); l2 = pl @ P["nsp.W"] + P["nsp.b"]; l2 = l2 - l2.max(-1, keepdims=True); p2 = np.exp(l2); p2 /= p2.sum(-1, keepdims=True)
    ns = float(-np.log(p2[np.arange(B), nl] + 1e-30).mean()); loss = mlm + (ns if nsp else 0.0)
    aux = dict(mlm_pred=pr.argmax(-1), nsp_pred=p2.argmax(-1), ce=ce, logit_std=float(lg.std()), cls_norm=float(np.linalg.norm(C, axis=-1).mean()), gelu_active=float((ce[4][-1][3][1] > 0).mean()))
    if not grad: return loss, mlm, ns, None, aux
    G = {k: np.zeros_like(v) for k, v in P.items()}; d = h.shape[-1]
    dl = pr.copy(); dl[np.arange(N), ml] -= 1; dl /= N
    G["tok"] += dl.T @ y if BUG != "tie" else 0; G["mlm.out_b"] += dl.sum(0); dy = dl @ P["tok"]
    dg = ln_b(dy, cy, G, "mlm.ln"); dzt = dg * gelu_d(zt, tt); G["mlm.W"] += hm.T @ dzt; G["mlm.b"] += dzt.sum(0); dhm = dzt @ P["mlm.W"].T
    dh = np.zeros_like(h); np.add.at(dh, (mb, mp), dhm)
    if nsp:
        d2 = p2.copy(); d2[np.arange(B), nl] -= 1; d2 /= B; G["nsp.W"] += pl.T @ d2; G["nsp.b"] += d2.sum(0)
        dpre = (d2 @ P["nsp.W"].T) * (1 - pl ** 2); G["pool.W"] += C.T @ dpre; G["pool.b"] += dpre.sum(0); dh[:, 0] += dpre @ P["pool.W"].T
    encode_b(dh, P, cfg, ce, G); return loss, mlm, ns, G, aux
