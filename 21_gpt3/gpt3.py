"""GPT-3 (Brown et al. 2020) in numpy with hand-written backward: the GPT-2 model of 20_gpt2 plus the one architectural change of paper section 2.1,
alternating dense and locally banded sparse attention layers (Sparse-Transformer style). cfg["attn"] = "dense" (every layer full causal), "alt" (layer 0,2,4.. dense, 1,3,5.. banded:
position i sees j in (i-win, i]) or "band" (all layers banded, used by the tests). The band is a mask on the dense score matrix, so there is no speed gain here, only the modelling effect.
Below: the GPT-2 docstring.
GPT-2 (Radford et al. 2019) in numpy with hand-written backward. Decoder-only causal Transformer, learned positions, GELU (tanh), weights of the output
projection tied to the token embedding (no bias). cfg["ln"] = "pre" (paper: LN at the input of each sub-block + a final LN) or "post" (BERT / Transformer style).
init(): normal(0, 0.02), positions 0.01, and (paper 2.3) the residual-path projections (Wo, W2) scaled by 1/sqrt(2*n_layer) (N = 2 residual layers per block)."""
import numpy as np
BUG = None  # negative controls: "gelu" wrong GELU derivative, "scale" attention backward without 1/sqrt(d_k), "tie" drops the output-side grad of the tied embedding,
#             "skip" drops the residual-path gradient, "nomask" removes the causal mask in the forward (used by the leakage test, gradcheck stays consistent),
#             "noband" removes the band (leak test for the receptive field), "bandstale" backward uses the attention of the UNBANDED softmax (wrong gradient, must be caught)

def init(V, d=128, h=4, ff=512, L=4, maxlen=128, seed=0, dtype=np.float32, std=0.02, scale_resid=True):
    r = np.random.default_rng(seed); P = {}
    g = lambda *s, sd=std: (r.standard_normal(s) * sd).astype(dtype); z = lambda n: np.zeros(n, dtype); o = lambda n: np.ones(n, dtype)
    rs = std / np.sqrt(2 * L) if scale_resid else std
    P["tok"] = g(V, d); P["pos"] = g(maxlen, d, sd=0.01)
    for l in range(L):
        n = f"l{l}"
        for w in "qkv": P[f"{n}.W{w}"] = g(d, d); P[f"{n}.b{w}"] = z(d)
        P[f"{n}.Wo"] = g(d, d, sd=rs); P[f"{n}.bo"] = z(d)
        P[f"{n}.ln1.g"] = o(d); P[f"{n}.ln1.b"] = z(d); P[f"{n}.W1"] = g(d, ff); P[f"{n}.b1"] = z(ff); P[f"{n}.W2"] = g(ff, d, sd=rs); P[f"{n}.b2"] = z(d)
        P[f"{n}.ln2.g"] = o(d); P[f"{n}.ln2.b"] = z(d)
    P["lnf.g"] = o(d); P["lnf.b"] = z(d)  # final LN: used in "pre" only (in "post" the last block already ends with an LN); stays in the dict with zero grad
    return P

def drop(x, p, rng):
    if not p or rng is None: return x, None
    m = ((rng.random(x.shape) >= p) / (1 - p)).astype(x.dtype); return x * m, m
dback = lambda dy, m: dy if m is None else dy * m

def ln_f(x, g, b, eps=1e-5):
    xc = x - x.mean(-1, keepdims=True); inv = 1 / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps); xh = xc * inv
    return xh * g + b, (xh, inv, g)
def ln_b(dy, c, G, n):
    xh, inv, g = c; d = dy.shape[-1]
    G[n + ".g"] += (dy * xh).reshape(-1, d).sum(0); G[n + ".b"] += dy.reshape(-1, d).sum(0)
    dxh = dy * g; return inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))

_c = np.sqrt(2 / np.pi)
def gelu(x):
    t = np.tanh(_c * (x + 0.044715 * x ** 3)); return 0.5 * x * (1 + t), t
def gelu_d(x, t):
    if BUG == "gelu": return 0.5 * (1 + t)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * _c * (1 + 3 * 0.044715 * x ** 2)

def win_of(cfg, l):  # band width of layer l, None = dense
    a = cfg.get("attn", "dense"); return cfg.get("win", 16) if a == "band" or (a == "alt" and l % 2 == 1) else None

def mha_f(P, n, x, h, win=None):  # causal self-attention: position i attends to j <= i only (and to j > i-win when win is set)
    B, T, d = x.shape; dk = d // h
    sp = lambda t: t.reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    q, k, v = sp(x @ P[n + ".Wq"] + P[n + ".bq"]), sp(x @ P[n + ".Wk"] + P[n + ".bk"]), sp(x @ P[n + ".Wv"] + P[n + ".bv"])
    s = q @ k.transpose(0, 1, 3, 2) / (dk ** .5); sm = lambda z: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(z - z.max(-1, keepdims=True)))
    m = np.tri(T, dtype=bool)
    if win is not None and BUG != "noband": m = m & ~np.tri(T, k=-win, dtype=bool)
    if BUG != "nomask": s = np.where(m, s, -1e30)
    a = sm(s)
    if BUG == "bandstale" and win is not None: a_bw = sm(np.where(np.tri(T, dtype=bool), q @ k.transpose(0, 1, 3, 2) / (dk ** .5), -1e30))  # forward output is banded, cached attention is not
    else: a_bw = a
    c = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
    return c @ P[n + ".Wo"] + P[n + ".bo"], (x, q, k, v, a_bw, c)
def mha_b(dy, P, n, cache, G, h):
    x, q, k, v, a, c = cache; B, T, d = x.shape; dk = d // h; fl = lambda t: t.reshape(-1, d)
    G[n + ".Wo"] += fl(c).T @ fl(dy); G[n + ".bo"] += fl(dy).sum(0)
    dc = (dy @ P[n + ".Wo"].T).reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    da = dc @ v.transpose(0, 1, 3, 2); dv = a.transpose(0, 1, 3, 2) @ dc
    ds = a * (da - (da * a).sum(-1, keepdims=True))  # softmax backward; masked entries have a=0 so ds=0 there
    if BUG != "scale": ds = ds / (dk ** .5)
    dq = ds @ k; dkk = ds.transpose(0, 1, 3, 2) @ q
    mg = lambda t: t.transpose(0, 2, 1, 3).reshape(B, T, d)
    dq, dkk, dv = mg(dq), mg(dkk), mg(dv); dx = 0
    for w, dz in (("q", dq), ("k", dkk), ("v", dv)):
        G[f"{n}.W{w}"] += fl(x).T @ fl(dz); G[f"{n}.b{w}"] += fl(dz).sum(0); dx = dx + dz @ P[f"{n}.W{w}"].T
    return dx

def ffn_f(P, n, x):
    z = x @ P[n + ".W1"] + P[n + ".b1"]; gz, t = gelu(z); return gz @ P[n + ".W2"] + P[n + ".b2"], (x, z, t, gz)
def ffn_b(df, P, n, c, G):
    x, z, t, gz = c; ff = gz.shape[-1]; d = df.shape[-1]
    G[n + ".W2"] += gz.reshape(-1, ff).T @ df.reshape(-1, d); G[n + ".b2"] += df.reshape(-1, d).sum(0)
    dz = (df @ P[n + ".W2"].T) * gelu_d(z, t)
    G[n + ".W1"] += x.reshape(-1, d).T @ dz.reshape(-1, ff); G[n + ".b1"] += dz.reshape(-1, ff).sum(0); return dz @ P[n + ".W1"].T

def forward(P, cfg, ids, rng):
    B, T = ids.shape; p = cfg["drop"]; pre = cfg["ln"] == "pre"; x = P["tok"][ids] + P["pos"][:T]; x, m0 = drop(x, p, rng); cs = []; resid = []
    for l in range(cfg["L"]):
        n = f"l{l}"; resid.append(float(np.sqrt((x ** 2).mean())))
        if pre:
            y, c1 = ln_f(x, P[n + ".ln1.g"], P[n + ".ln1.b"]); a, ca = mha_f(P, n, y, cfg["h"], win_of(cfg, l)); a, ma = drop(a, p, rng); x1 = x + a
            y2, c2 = ln_f(x1, P[n + ".ln2.g"], P[n + ".ln2.b"]); f, cf = ffn_f(P, n, y2); f, mf = drop(f, p, rng); x = x1 + f
        else:
            a, ca = mha_f(P, n, x, cfg["h"], win_of(cfg, l)); a, ma = drop(a, p, rng); x1, c1 = ln_f(x + a, P[n + ".ln1.g"], P[n + ".ln1.b"])
            f, cf = ffn_f(P, n, x1); f, mf = drop(f, p, rng); x, c2 = ln_f(x1 + f, P[n + ".ln2.g"], P[n + ".ln2.b"])
        cs.append((c1, ca, ma, c2, cf, mf))
    resid.append(float(np.sqrt((x ** 2).mean())))
    xf, cfin = ln_f(x, P["lnf.g"], P["lnf.b"]) if pre else (x, None)
    return xf, (ids, m0, cs, cfin, resid)
def backward(dxf, P, cfg, cache, G):
    ids, m0, cs, cfin, _ = cache; pre = cfg["ln"] == "pre"; sk = 0.0 if BUG == "skip" else 1.0
    dx = ln_b(dxf, cfin, G, "lnf") if pre else dxf
    for l in reversed(range(cfg["L"])):
        n = f"l{l}"; c1, ca, ma, c2, cf, mf = cs[l]
        if pre:
            df = dback(dx, mf); dx1 = sk * dx + ln_b(ffn_b(df, P, n, cf, G), c2, G, n + ".ln2")
            da = dback(dx1, ma); dx = sk * dx1 + ln_b(mha_b(da, P, n, ca, G, cfg["h"]), c1, G, n + ".ln1")
        else:
            dz = ln_b(dx, c2, G, n + ".ln2"); df = dback(dz, mf); dx1 = sk * dz + ffn_b(df, P, n, cf, G)
            dz = ln_b(dx1, c1, G, n + ".ln1"); da = dback(dz, ma); dx = sk * dz + mha_b(da, P, n, ca, G, cfg["h"])
    dx = dback(dx, m0); B, T, _ = dx.shape
    np.add.at(G["tok"], ids, dx); G["pos"][:T] += dx.sum(0)

def logits_of(P, cfg, ids, rng=None):
    xf, cache = forward(P, cfg, ids, rng); return xf @ P["tok"].T, xf, cache

def loss_grads(P, cfg, ids, tgt, rng=None, grad=True):
    """ids, tgt: (B,T) int. Loss = mean next-token CE over all B*T positions. Returns (loss, G, aux)."""
    lg, xf, cache = logits_of(P, cfg, ids, rng); B, T, V = lg.shape; lg = lg - lg.max(-1, keepdims=True); pr = np.exp(lg); pr /= pr.sum(-1, keepdims=True)
    nll = -np.log(np.take_along_axis(pr, tgt[..., None], -1)[..., 0] + 1e-30); loss = float(nll.mean())
    aux = dict(nll=nll, logit_std=float(lg.std()), resid=cache[4], attn_last=cache[2][-1][1][4], gelu_active=float((cache[2][-1][4][1] > 0).mean()))
    if not grad: return loss, None, aux
    G = {k: np.zeros_like(v) for k, v in P.items()}; N = B * T
    dl = pr.copy(); np.put_along_axis(dl, tgt[..., None], np.take_along_axis(dl, tgt[..., None], -1) - 1, -1); dl /= N; dl = dl.reshape(N, V)
    G["tok"] += dl.T @ xf.reshape(N, -1) if BUG != "tie" else 0; dxf = (dl @ P["tok"]).reshape(B, T, -1)
    backward(dxf, P, cfg, cache, G); return loss, G, aux

def generate(P, cfg, ids, n, rng, temp=1.0, topk=40, maxlen=128):
    ids = list(ids)
    for _ in range(n):
        w = np.array([ids[-maxlen:]]); lg = logits_of(P, {**cfg, "drop": 0.0}, w)[0][0, -1].astype(np.float64) / temp
        if topk: lg[lg < np.sort(lg)[-topk]] = -1e30
        p = np.exp(lg - lg.max()); p /= p.sum(); ids.append(int(rng.choice(len(p), p=p)))
    return ids
