"""Pointer Networks (Vinyals, Fortunato, Jaitly 2015) in numpy, batched, hand-written backward.
Encoder LSTM over [END row; n input rows], decoder LSTM starting from the encoder's final (h, c).
Decoder input at step t is the embedded input row that was selected at step t-1 (row 0 = END token at t=0).
Three output heads, same encoder/decoder, so the ONLY difference between arms is the output layer:
  ptr    the paper: u_j = v^T tanh(Ua e_j + Wa d), p(next) = softmax_j(u)  -> output "vocab" is the input positions (any n)
  att    LSTM + attention, fixed vocab: c = sum_j softmax(u)_j e_j, logits = [d; c] Wo + bo over V = n_max_train + 1 ids
  plain  LSTM seq2seq, fixed vocab: logits = d Wo + bo, no attention
Attention (attend) is copied from 17_bahdanau_attention/attn_nmt.py (additive, e = va^T tanh(Wa s + Ua h_j)).
Index 0 = END everywhere (position 0 of the input is the END row [0,0,1])."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))
BUG = None  # test-only: inject a known backward bug (see test_gradcheck.py)


def init(mode, V=0, E=64, H=128, A=64, din=3, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed); u = lambda *s: (r.standard_normal(s) / np.sqrt(s[0])).astype(dtype)
    p = {"We": u(din, E), "be": np.zeros(E, dtype)}
    for n in "ed":
        p[f"Wx_{n}"] = u(E, 4 * H); p[f"Wh_{n}"] = u(H, 4 * H); p[f"b_{n}"] = np.zeros(4 * H, dtype); p[f"b_{n}"][H:2 * H] = 1  # forget bias 1
    if mode in ("ptr", "att"): p.update(Wa=u(H, A), Ua=u(H, A), va=(r.standard_normal(A) / np.sqrt(A)).astype(dtype))
    if mode == "att": p.update(Wo=u(2 * H, V), bo=np.zeros(V, dtype))
    if mode == "plain": p.update(Wo=u(H, V), bo=np.zeros(V, dtype))
    return p


def lstm_fwd(Wx, Wh, b, x, h, c):
    H = h.shape[1]; a = x @ Wx + h @ Wh + b
    i = sig(a[:, :H]); f = sig(a[:, H:2 * H]); g = np.tanh(a[:, 2 * H:3 * H]); o = sig(a[:, 3 * H:])
    c2 = f * c + i * g; tc = np.tanh(c2); return o * tc, c2, (x, h, c, i, f, g, o, tc)


def lstm_back(Wx, Wh, Gx, Gh, Gb, dh2, dc2, k):
    x, h, c, i, f, g, o, tc = k
    do = dh2 * tc; dc2 = dc2 + dh2 * o * (1 - tc ** 2)
    di = dc2 * g; dg = dc2 * i; df = dc2 * c; dc = dc2 * f
    if BUG == "no_forget_grad": df = df * 0
    da = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)], 1)
    Gx += x.T @ da; Gh += h.T @ da; Gb += da.sum(0)
    return da @ Wx.T, da @ Wh.T, dc


def attend(p, s, H, Uah, smask):  # copied from 17_bahdanau_attention/attn_nmt.py (smask is all ones here)
    th = np.tanh((s @ p["Wa"])[:, None] + Uah); e = th @ p["va"]
    e = np.where(smask > 0, e, -1e30); e = e - e.max(1, keepdims=True); al = np.exp(e); al /= al.sum(1, keepdims=True)
    return th, al, np.einsum("bj,bjd->bd", al, H)


def encode(p, X):
    B, N, _ = X.shape; Em = X @ p["We"] + p["be"]; H = p["Wh_e"].shape[0]
    h = np.zeros((B, H), X.dtype); c = np.zeros_like(h); Hs = np.zeros((B, N, H), X.dtype); ks = []
    for t in range(N):
        h, c, k = lstm_fwd(p["Wx_e"], p["Wh_e"], p["b_e"], Em[:, t], h, c); Hs[:, t] = h; ks.append(k)
    return Em, Hs, h, c, ks


def dec_step(p, mode, xin, h, c, Hs, Uah, ones):
    """one decoder step -> (h2, c2, prob over output ids, cache)"""
    h2, c2, k = lstm_fwd(p["Wx_d"], p["Wh_d"], p["b_d"], xin, h, c)
    if mode == "plain":
        lg = h2 @ p["Wo"] + p["bo"]; pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); return h2, c2, pr, (k, h2, None, None, None)
    th, al, ctx = attend(p, h2, Hs, Uah, ones)
    if mode == "ptr": return h2, c2, al, (k, h2, th, al, None)
    cat = np.concatenate([h2, ctx], 1); lg = cat @ p["Wo"] + p["bo"]; pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    return h2, c2, pr, (k, h2, th, al, (cat, pr))


def loss_grads(p, mode, X, tgt, tmask, want_grads=True):
    """X (B,N,din) with row 0 = END; tgt (B,T) ids in 0..N-1 (0 = END); tmask (B,T). Loss = mean CE over valid target tokens.
    Returns loss, grads, and diagnostics (token accuracy under teacher forcing, mean attention entropy)."""
    B, N, _ = X.shape; T = tgt.shape[1]; Hn = p["Wh_e"].shape[0]; dt = X.dtype
    Em, Hs, h, c, eks = encode(p, X); ones = np.ones((B, N), dt); Uah = Hs @ p["Ua"] if mode != "plain" else None
    prev = np.zeros(B, int); cache = []; L = 0.0; n = tmask.sum(); correct = 0.0; ent = 0.0; ar = np.arange(B)
    for t in range(T):
        h, c, pr, k = dec_step(p, mode, Em[ar, prev], h, c, Hs, Uah, ones)
        idx = tgt[:, t]; w = tmask[:, t]; L -= (np.log(pr[ar, idx] + 1e-30) * w).sum(); correct += ((pr.argmax(1) == idx) * w).sum()
        if k[3] is not None: ent += (-(k[3] * np.log(k[3] + 1e-30)).sum(1) * w).sum()
        cache.append((k, prev.copy(), pr)); prev = idx
    L /= n; diag = dict(tok_acc=correct / n, att_entropy=ent / n)
    if not want_grads: return L, None, diag
    G = {k_: np.zeros_like(v) for k_, v in p.items()}; dh = np.zeros((B, Hn), dt); dc = np.zeros_like(dh)
    dHs = np.zeros_like(Hs); dUah = np.zeros_like(Uah) if Uah is not None else None; dEm = np.zeros_like(Em)
    for t in range(T - 1, -1, -1):
        (lk, d, th, al, extra), prev, pr = cache[t]; idx = tgt[:, t]; w = (tmask[:, t] / n)[:, None]
        oh = np.zeros_like(pr); oh[ar, idx] = 1; dlog = (pr - oh) * w; dd = np.zeros_like(d); de = None
        if mode == "plain": G["Wo"] += d.T @ dlog; G["bo"] += dlog.sum(0); dd = dlog @ p["Wo"].T
        elif mode == "ptr": de = dlog  # d(softmax CE)/d(logit) = pr - onehot, and pr = al
        else:
            cat, _ = extra; G["Wo"] += cat.T @ dlog; G["bo"] += dlog.sum(0); dcat = dlog @ p["Wo"].T; dd = dcat[:, :Hn]; dctx = dcat[:, Hn:]
            dal = np.einsum("bd,bjd->bj", dctx, Hs); dHs += al[:, :, None] * dctx[:, None, :]
            de = dal if BUG == "no_softmax_jac" else al * (dal - (al * dal).sum(1, keepdims=True))
        if de is not None:
            G["va"] += np.einsum("bj,bja->a", de, th); dpre = de[:, :, None] * p["va"] * (1 - th ** 2)
            dap = dpre.sum(1); G["Wa"] += d.T @ dap; dd = dd + dap @ p["Wa"].T; dUah += dpre
        dxin, dh, dc = lstm_back(p["Wx_d"], p["Wh_d"], G["Wx_d"], G["Wh_d"], G["b_d"], dd + dh, dc, lk)
        if BUG == "no_state_carry": dh = dh * 0; dc = dc * 0
        np.add.at(dEm, (ar, prev), dxin)
    if mode != "plain": G["Ua"] += Hs.reshape(B * N, -1).T @ dUah.reshape(B * N, -1); dHs += dUah @ p["Ua"].T
    for t in range(N - 1, -1, -1):  # encoder; dh, dc carry in from the decoder's initial state
        dx, dh, dc = lstm_back(p["Wx_e"], p["Wh_e"], G["Wx_e"], G["Wh_e"], G["b_e"], dHs[:, t] + dh, dc, eks[t]); dEm[:, t] += dx
    G["We"] += X.reshape(B * N, -1).T @ dEm.reshape(B * N, -1); G["be"] += dEm.sum((0, 1))
    return L, G, diag


def greedy(p, mode, X, maxT):
    """greedy decode, stops a row at the first END (id 0). Returns ids (B,maxT), 0 after END. ids >= N (fixed vocab) are fed as END and kept in the output."""
    B, N, _ = X.shape; Em, Hs, h, c, _ = encode(p, X); ones = np.ones((B, N), X.dtype); Uah = Hs @ p["Ua"] if mode != "plain" else None
    prev = np.zeros(B, int); out = np.zeros((B, maxT), int); done = np.zeros(B, bool); ar = np.arange(B)
    for t in range(maxT):
        h, c, pr, _ = dec_step(p, mode, Em[ar, prev], h, c, Hs, Uah, ones); w = pr.argmax(1)
        out[:, t] = np.where(done, 0, w); done |= w == 0; prev = np.where(w < N, w, 0)
        if done.all(): break
    return out
