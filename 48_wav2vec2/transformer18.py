"""Transformer (Vaswani et al. 2017) in numpy with hand-written backward. Post-LN, sinusoidal PE, multi-head scaled dot-product attention."""
import numpy as np
BUG = False  # negative control for the gradcheck: drops the 1/sqrt(d_k) in the attention backward

def init(Vs, Vt, d=128, h=4, ff=512, L=2, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed); P = {}
    g = lambda *s, sc: (r.standard_normal(s) * sc).astype(dtype)
    xav = lambda a, b: g(a, b, sc=np.sqrt(2 / (a + b)))
    P["emb_s"] = g(Vs, d, sc=d ** -.5); P["emb_t"] = g(Vt, d, sc=d ** -.5)  # emb_t also is the output projection (tied)
    def att(n):
        for w in "qkvo": P[f"{n}.W{w}"] = xav(d, d)
    def ln(n): P[n + ".g"] = np.ones(d, dtype); P[n + ".b"] = np.zeros(d, dtype)
    def ffn(n):
        P[n + ".W1"] = xav(d, ff); P[n + ".b1"] = np.zeros(ff, dtype); P[n + ".W2"] = xav(ff, d); P[n + ".b2"] = np.zeros(d, dtype)
    for l in range(L): att(f"e{l}.sa"); ln(f"e{l}.ln1"); ffn(f"e{l}.ff"); ln(f"e{l}.ln2")
    for l in range(L): att(f"d{l}.sa"); ln(f"d{l}.ln1"); att(f"d{l}.ca"); ln(f"d{l}.ln2"); ffn(f"d{l}.ff"); ln(f"d{l}.ln3")
    return P

def pos_enc(T, d):  # PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)
    pos = np.arange(T)[:, None]; i = np.arange(0, d, 2)[None]; ang = pos / 10000 ** (i / d)
    pe = np.zeros((T, d)); pe[:, 0::2] = np.sin(ang); pe[:, 1::2] = np.cos(ang); return pe

def drop(x, p, rng):
    if not p or rng is None: return x, None
    m = ((rng.random(x.shape) >= p) / (1 - p)).astype(x.dtype); return x * m, m
dback = lambda dy, m: dy if m is None else dy * m

def ln_f(x, g, b, eps=1e-6):
    xc = x - x.mean(-1, keepdims=True); inv = 1 / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps); xh = xc * inv
    return xh * g + b, (xh, inv, g)
def ln_b(dy, c, G, n):
    xh, inv, g = c; d = dy.shape[-1]
    G[n + ".g"] += (dy * xh).reshape(-1, d).sum(0); G[n + ".b"] += dy.reshape(-1, d).sum(0)
    dxh = dy * g; return inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))

def ffn_f(P, n, x):
    z = x @ P[n + ".W1"] + P[n + ".b1"]; r = np.maximum(z, 0); return r @ P[n + ".W2"] + P[n + ".b2"], (x, z, r)
def ffn_b(dy, P, n, c, G):
    x, z, r = c; d = x.shape[-1]; f = r.shape[-1]
    G[n + ".W2"] += r.reshape(-1, f).T @ dy.reshape(-1, d); G[n + ".b2"] += dy.reshape(-1, d).sum(0)
    dz = (dy @ P[n + ".W2"].T) * (z > 0)
    G[n + ".W1"] += x.reshape(-1, d).T @ dz.reshape(-1, f); G[n + ".b1"] += dz.reshape(-1, f).sum(0); return dz @ P[n + ".W1"].T

def mha_f(P, n, xq, xkv, mask, h):  # mask: bool, True = may attend, broadcast to (B,h,Tq,Tk)
    B, Tq, d = xq.shape; Tk = xkv.shape[1]; dk = d // h
    sp = lambda t, T: t.reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    q, k, v = sp(xq @ P[n + ".Wq"], Tq), sp(xkv @ P[n + ".Wk"], Tk), sp(xkv @ P[n + ".Wv"], Tk)
    s = np.where(mask, q @ k.transpose(0, 1, 3, 2) / (dk ** .5), -1e9)
    s = s - s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
    c = (a @ v).transpose(0, 2, 1, 3).reshape(B, Tq, d)
    return c @ P[n + ".Wo"], (xq, xkv, q, k, v, a, c)
def mha_b(dy, P, n, cache, G, h):
    xq, xkv, q, k, v, a, c = cache; B, Tq, d = xq.shape; Tk = xkv.shape[1]; dk = d // h
    G[n + ".Wo"] += c.reshape(-1, d).T @ dy.reshape(-1, d)
    dc = (dy @ P[n + ".Wo"].T).reshape(B, Tq, h, dk).transpose(0, 2, 1, 3)
    da = dc @ v.transpose(0, 1, 3, 2); dv = a.transpose(0, 1, 3, 2) @ dc
    ds = a * (da - (da * a).sum(-1, keepdims=True))  # softmax backward; masked entries have a=0 so ds=0
    if not BUG: ds = ds / (dk ** .5)
    dq = ds @ k; dkk = ds.transpose(0, 1, 3, 2) @ q
    mg = lambda t, T: t.transpose(0, 2, 1, 3).reshape(B, T, d)
    dq, dkk, dv = mg(dq, Tq), mg(dkk, Tk), mg(dv, Tk)
    G[n + ".Wq"] += xq.reshape(-1, d).T @ dq.reshape(-1, d)
    G[n + ".Wk"] += xkv.reshape(-1, d).T @ dkk.reshape(-1, d); G[n + ".Wv"] += xkv.reshape(-1, d).T @ dv.reshape(-1, d)
    return dq @ P[n + ".Wq"].T, dkk @ P[n + ".Wk"].T + dv @ P[n + ".Wv"].T  # (grad xq, grad xkv)

def embed_f(P, key, ids, cfg, rng):
    d = cfg["d"]; x = P[key][ids] * d ** .5
    if cfg["pe"]: x = x + pos_enc(ids.shape[1], d).astype(x.dtype)
    x, m = drop(x, cfg["drop"], rng); return x, (ids, m)

def encode(P, cfg, src, smask, rng):
    x, ec = embed_f(P, "emb_s", src, cfg, rng); mask = smask[:, None, None, :] > 0; cs = []
    for l in range(cfg["L"]):
        a, ca = mha_f(P, f"e{l}.sa", x, x, mask, cfg["h"]); a, ma = drop(a, cfg["drop"], rng); y, c1 = ln_f(x + a, P[f"e{l}.ln1.g"], P[f"e{l}.ln1.b"])
        f, cf = ffn_f(P, f"e{l}.ff", y); f, mf = drop(f, cfg["drop"], rng); x, c2 = ln_f(y + f, P[f"e{l}.ln2.g"], P[f"e{l}.ln2.b"]); cs.append((ca, ma, c1, cf, mf, c2))
    return x, (ec, cs)
def encode_b(dx, P, cfg, cache, G):
    ec, cs = cache
    for l in reversed(range(cfg["L"])):
        ca, ma, c1, cf, mf, c2 = cs[l]; dz = ln_b(dx, c2, G, f"e{l}.ln2")
        dy = dz + ffn_b(dback(dz, mf), P, f"e{l}.ff", cf, G); dz = ln_b(dy, c1, G, f"e{l}.ln1")
        dq, dkv = mha_b(dback(dz, ma), P, f"e{l}.sa", ca, G, cfg["h"]); dx = dz + dq + dkv
    ids, m = ec; np.add.at(G["emb_s"], ids, dback(dx, m) * (cfg["d"] ** .5))

def decode(P, cfg, tin, enc, smask, rng):
    x, ec = embed_f(P, "emb_t", tin, cfg, rng); T = tin.shape[1]; cm = np.tril(np.ones((T, T), bool))[None, None]; xm = smask[:, None, None, :] > 0; cs = []
    for l in range(cfg["L"]):
        a, ca = mha_f(P, f"d{l}.sa", x, x, cm, cfg["h"]); a, ma = drop(a, cfg["drop"], rng); y, c1 = ln_f(x + a, P[f"d{l}.ln1.g"], P[f"d{l}.ln1.b"])
        a2, cx = mha_f(P, f"d{l}.ca", y, enc, xm, cfg["h"]); a2, mx = drop(a2, cfg["drop"], rng); y2, c2 = ln_f(y + a2, P[f"d{l}.ln2.g"], P[f"d{l}.ln2.b"])
        f, cf = ffn_f(P, f"d{l}.ff", y2); f, mf = drop(f, cfg["drop"], rng); x, c3 = ln_f(y2 + f, P[f"d{l}.ln3.g"], P[f"d{l}.ln3.b"]); cs.append((ca, ma, c1, cx, mx, c2, cf, mf, c3))
    return x, (ec, cs)
def decode_b(dx, P, cfg, cache, G):  # returns grad wrt encoder output
    ec, cs = cache; denc = 0
    for l in reversed(range(cfg["L"])):
        ca, ma, c1, cx, mx, c2, cf, mf, c3 = cs[l]; dz = ln_b(dx, c3, G, f"d{l}.ln3")
        dy2 = dz + ffn_b(dback(dz, mf), P, f"d{l}.ff", cf, G); dz = ln_b(dy2, c2, G, f"d{l}.ln2")
        dq, dkv = mha_b(dback(dz, mx), P, f"d{l}.ca", cx, G, cfg["h"]); denc = denc + dkv; dy = dz + dq
        dz = ln_b(dy, c1, G, f"d{l}.ln1"); dq, dkv = mha_b(dback(dz, ma), P, f"d{l}.sa", ca, G, cfg["h"]); dx = dz + dq + dkv
    ids, m = ec; np.add.at(G["emb_t"], ids, dback(dx, m) * (cfg["d"] ** .5)); return denc

def loss_grads(P, cfg, src, smask, tin, tout, tmask, rng=None, grad=True, ls=0.1):
    """Label-smoothed CE (target = (1-ls) onehot + ls/V), mean over real target tokens. Returns (loss, nll, G, aux)."""
    enc, ce = encode(P, cfg, src, smask, rng); h, cd = decode(P, cfg, tin, enc, smask, rng)
    lg = h @ P["emb_t"].T; V = lg.shape[-1]; lg = lg - lg.max(-1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    n = tmask.sum(); nll_t = -np.take_along_axis(lp, tout[..., None], -1)[..., 0]
    nll = float((nll_t * tmask).sum() / n); loss = float((((1 - ls) * nll_t - ls * lp.mean(-1)) * tmask).sum() / n)
    aux = dict(ce=ce, cd=cd, logit_std=float(lg.std()))
    if not grad: return loss, nll, None, aux
    G = {k: np.zeros_like(v) for k, v in P.items()}
    q = np.full(lp.shape, ls / V, lp.dtype); np.put_along_axis(q, tout[..., None], (1 - ls) + ls / V, -1)
    dl = (np.exp(lp) - q) * (tmask / n)[..., None]; d = h.shape[-1]
    G["emb_t"] += dl.reshape(-1, V).T @ h.reshape(-1, d)
    denc = decode_b(dl @ P["emb_t"], P, cfg, cd, G); encode_b(denc, P, cfg, ce, G); return loss, nll, G, aux

def greedy(P, cfg, src, smask, maxlen=13, bos=1, eos=2):
    enc, _ = encode(P, cfg, src, smask, None); B = src.shape[0]; ys = np.full((B, 1), bos); done = np.zeros(B, bool)
    for _ in range(maxlen):
        h, _ = decode(P, cfg, ys, enc, smask, None); nxt = (h[:, -1] @ P["emb_t"].T).argmax(-1); nxt[done] = 0
        ys = np.concatenate([ys, nxt[:, None]], 1); done |= nxt == eos
        if done.all(): break
    return ys[:, 1:]
