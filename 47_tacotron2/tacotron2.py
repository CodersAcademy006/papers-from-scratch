"""Tacotron 2 (Shen et al. 2018) spectrogram predictor in numpy, batched, manual backprop. Scaled down, see JOURNAL.md deviations.
  encoder   char embedding -> 2 x conv(k5, ReLU) -> BiLSTM, annotation = [fwd ; bwd]
  decoder   prev mel frame -> prenet (2 x FC+ReLU+dropout) ; x = [prenet ; ctx_{t-1}] -> LSTM -> h_t
  attention location-sensitive: e_tj = v^T tanh(Wq h_t + Wm m_j + Wl conv(cum_alpha)_j + b), cum_alpha = sum of all previous alphas
  outputs   y_t = Wo [h_t ; ctx_t] (r mel frames), stop_t = Ws [h_t ; ctx_t] (logit)
  post-net  conv stack (tanh, last linear) predicts a residual added to the decoder mel
  loss      MSE(pre) + MSE(post) + BCE(stop)
Teacher forcing in training, free running (stop token) at inference. Convs are 'same' padded, features are (B, T, C)."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))
BUGS = set()  # test_gradcheck.py injects known backward bugs here (negative controls); empty in real use
CHARS = " ,.?!'-abcdefghijklmnopqrstuvwxyz"  # id 0 = pad, 1.. = CHARS
VOCAB = len(CHARS) + 1


def init(M=40, E=64, C=64, K=5, He=64, Hd=128, A=64, F=8, KL=9, P=64, Cp=64, nPost=3, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed); D = 2 * He
    u = lambda fi, *s: (r.standard_normal(s) * np.sqrt(1 / fi)).astype(dtype)
    z = lambda *s: np.zeros(s, dtype)
    lstm = lambda i, h: (u(i + h, i + h, 4 * h), np.concatenate([z(h), np.ones(h, dtype), z(2 * h)]))  # forget bias 1
    p = {"emb": u(1, VOCAB, E) * 0.5, "c1w": u(K * E, K * E, C), "c1b": z(C), "c2w": u(K * C, K * C, C), "c2b": z(C)}
    for d in "fb": p[f"l{d}w"], p[f"l{d}b"] = lstm(C, He)
    p.update(p1w=u(M, M, P), p1b=z(P), p2w=u(P, P, P), p2b=z(P)); p["dw"], p["db"] = lstm(P + D, Hd)
    p.update(Wq=u(Hd, Hd, A), Wm=u(D, D, A), Wl=u(F, F, A), ba=z(A), va=u(A, A), Kf=u(KL, KL, F) * 3)
    p.update(Wo=u(Hd + D, Hd + D, M * 1) * 0.5, bo=z(M), Ws=u(Hd + D, Hd + D) * 0.5, bs=z(1))  # Wo/bo reshaped to (.., M*r) in init_r
    for l in range(nPost):
        ci, co = (M if l == 0 else Cp), (M if l == nPost - 1 else Cp); p[f"n{l}w"] = u(K * ci, K * ci, co); p[f"n{l}b"] = z(co)
    return p


def init_r(r_, **kw):
    """init with r frames per decoder step (output layer width M*r)."""
    p = init(**kw); M = p["bo"].shape[0]; g = np.random.default_rng(1)
    p["Wo"] = (g.standard_normal((p["Wo"].shape[0], M * r_)) * np.sqrt(1 / p["Wo"].shape[0]) * 0.5).astype(p["Wo"].dtype); p["bo"] = np.zeros(M * r_, p["bo"].dtype)
    return p


# ---------- conv1d ('same', stride 1) as im2col ----------
def conv_fwd(X, W, b, k):
    B, T, Ci = X.shape; pd = k // 2; Xp = np.pad(X, ((0, 0), (pd, pd), (0, 0)))
    cols = np.concatenate([Xp[:, j:j + T] for j in range(k)], 2); Y = cols @ W
    return (Y if b is None else Y + b), cols


def conv_bwd(dY, cols, W, k, Ci):
    B, T, _ = dY.shape; pd = k // 2; dW = cols.reshape(B * T, -1).T @ dY.reshape(B * T, -1); db = dY.sum((0, 1))
    dc = dY @ W.T; dXp = np.zeros((B, T + 2 * pd, Ci), dY.dtype)
    for j in range(k): dXp[:, j:j + T] += dc[:, :, j * Ci:(j + 1) * Ci]
    return dXp[:, pd:pd + T], dW, db


# ---------- LSTM cell (gate order i,f,g,o) ----------
def cell_fwd(W, b, x, h, c):
    H = h.shape[1]; z = np.concatenate([x, h], 1); a = z @ W + b
    i = sig(a[:, :H]); f = sig(a[:, H:2 * H]); g = np.tanh(a[:, 2 * H:3 * H]); o = sig(a[:, 3 * H:]); cn = f * c + i * g; tc = np.tanh(cn)
    return o * tc, cn, (z, c, i, f, g, o, tc)


def cell_bwd(W, cache, dh, dc, Ein):
    z, c, i, f, g, o, tc = cache; dc = dc + dh * o * (1 - tc ** 2)
    da = np.concatenate([dc * g * i * (1 - i), dc * c * f * (1 - f), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], 1)
    dz = da @ W.T; return dz[:, :Ein], dz[:, Ein:], dc * f, z.T @ da, da.sum(0)


def lstm_seq(W, b, X, mask, rev):
    """masked scan, state held at pads (as in paper 17). X (B,T,E), mask (B,T). returns H (B,T,H), zero at pads."""
    B, T, _ = X.shape; Hn = b.shape[0] // 4; h = np.zeros((B, Hn), X.dtype); c = np.zeros_like(h); H = np.zeros((B, T, Hn), X.dtype); cache = [None] * T
    for t in (range(T - 1, -1, -1) if rev else range(T)):
        m = mask[:, t, None]; hn, cn, ca = cell_fwd(W, b, X[:, t], h, c); cache[t] = (ca, m); h = m * hn + (1 - m) * h; c = m * cn + (1 - m) * c; H[:, t] = h * m
    return H, cache


def lstm_seq_bwd(W, cache, dH, rev, Ein):
    B, T, Hn = dH.shape; dh = np.zeros((B, Hn), dH.dtype); dc = np.zeros_like(dh); dX = np.zeros((B, T, Ein), dH.dtype); dW = 0; db = 0
    for t in (range(T) if rev else range(T - 1, -1, -1)):
        ca, m = cache[t]; dht = dh + dH[:, t] * m
        dx, dhp, dcp, dw, dbb = cell_bwd(W, ca, m * dht, m * dc, Ein); dh = dhp + (1 - m) * dht; dc = dcp + (1 - m) * dc; dX[:, t] = dx; dW = dW + dw; db = db + dbb
    return dX, dW, db


def encode(p, txt, cm, K=5):
    X = p["emb"][txt] * cm[..., None]; a1, c1 = conv_fwd(X, p["c1w"], p["c1b"], K); h1 = np.maximum(a1, 0) * cm[..., None]
    a2, c2 = conv_fwd(h1, p["c2w"], p["c2b"], K); h2 = np.maximum(a2, 0) * cm[..., None]
    Hf, cf = lstm_seq(p["lfw"], p["lfb"], h2, cm, False); Hb, cb = lstm_seq(p["lbw"], p["lbb"], h2, cm, True)
    return np.concatenate([Hf, Hb], 2), (X, c1, h1, a1, c2, h2, a2, cf, cb)


def softmax_masked(e, cm):
    e = np.where(cm > 0, e, -1e30); e = e - e.max(1, keepdims=True); al = np.exp(e); return al / al.sum(1, keepdims=True)


def postnet(p, pre, nPost, K=5):
    h = pre; cache = []
    for l in range(nPost):
        a, cols = conv_fwd(h, p[f"n{l}w"], p[f"n{l}b"], K); out = np.tanh(a) if l < nPost - 1 else a; cache.append((cols, out, h.shape[2])); h = out
    return pre + h, cache


def loss_grads(p, txt, cm, mel, fm, stop_t, r, dm1=None, dm2=None, want_grads=True, K=5, KL=9):
    """txt (B,Tc) ids, cm (B,Tc) char mask, mel (B,Td*r,M) normalised targets, fm (B,Td*r) frame mask, stop_t (B,Td) 0/1 targets, dm1/dm2 (Td,B,P) prenet dropout masks (already scaled)."""
    B, Tc = txt.shape; Td = mel.shape[1] // r; M = mel.shape[2]; Hd = p["db"].shape[0] // 4; D = p["Wm"].shape[0]; P = p["p2b"].shape[0]; nPost = sum(1 for k in p if k.startswith("n") and k.endswith("w"))
    if dm1 is None: dm1 = dm2 = np.ones((Td, B, P), mel.dtype)
    enc, ec = encode(p, txt, cm, K); mem = enc @ p["Wm"]
    h = np.zeros((B, Hd), mel.dtype); c = np.zeros_like(h); ctx = np.zeros((B, D), mel.dtype); cum = np.zeros((B, Tc), mel.dtype); cache = []; Y = np.zeros((B, Td, M * r), mel.dtype); S = np.zeros((B, Td)); AL = np.zeros((B, Td, Tc), mel.dtype)
    for t in range(Td):
        prev = mel[:, t * r - 1] if t else np.zeros((B, M), mel.dtype)
        a1 = prev @ p["p1w"] + p["p1b"]; p1 = np.maximum(a1, 0) * dm1[t]; a2 = p1 @ p["p2w"] + p["p2b"]; p2 = np.maximum(a2, 0) * dm2[t]
        x = np.concatenate([p2, ctx], 1); h, c, lc = cell_fwd(p["dw"], p["db"], x, h, c)
        q = h @ p["Wq"]; f, fcols = conv_fwd(cum[:, :, None], p["Kf"], None, KL); s = np.tanh(q[:, None] + mem + f @ p["Wl"] + p["ba"])
        al = softmax_masked(s @ p["va"], cm); ctxn = np.einsum("bt,btd->bd", al, enc); oin = np.concatenate([h, ctxn], 1)
        Y[:, t] = oin @ p["Wo"] + p["bo"]; S[:, t] = oin @ p["Ws"] + p["bs"][0]; AL[:, t] = al
        cache.append((prev, a1, p1, a2, lc, f, fcols, s, al, oin, dm1[t], dm2[t])); cum = cum + al; ctx = ctxn
    pre = Y.reshape(B, Td * r, M); post, pc = postnet(p, pre, nPost, K); nf = fm.sum() * M
    d1 = (pre - mel) * fm[..., None]; d2 = (post - mel) * fm[..., None]; Lp = (d1 * (pre - mel)).sum() / nf; Lq = (d2 * (post - mel)).sum() / nf
    sp = sig(S); Ls = -(stop_t * np.log(sp + 1e-12) + (1 - stop_t) * np.log(1 - sp + 1e-12)).mean(); L = Lp + Lq + Ls
    aux = dict(L_pre=float(Lp), L_post=float(Lq), L_stop=float(Ls), alpha=AL, pre=pre, post=post, stop=sp)
    if not want_grads: return L, None, aux
    G = {k: np.zeros_like(v) for k, v in p.items()}
    dpost = 2 * d2 / nf; dh_ = dpost; dpre = dpost.copy()
    for l in range(nPost - 1, -1, -1):
        cols, out, Ci = pc[l]
        if l < nPost - 1: dh_ = dh_ * (1 - out ** 2)
        dh_, G[f"n{l}w"], G[f"n{l}b"] = conv_bwd(dh_, cols, p[f"n{l}w"], K, Ci)
    dpre = dpre + dh_ + 2 * d1 / nf; dY = dpre.reshape(B, Td, M * r); dS = (sp - stop_t) / (B * Td)
    dh = np.zeros((B, Hd), mel.dtype); dc = np.zeros_like(dh); dctx_n = np.zeros((B, D), mel.dtype); dcum = np.zeros((B, Tc), mel.dtype); denc = np.zeros_like(enc); dmem = np.zeros_like(mem)
    for t in range(Td - 1, -1, -1):
        prev, a1, p1, a2, lc, f, fcols, s, al, oin, m1, m2 = cache[t]
        G["Wo"] += oin.T @ dY[:, t]; G["bo"] += dY[:, t].sum(0); G["Ws"] += oin.T @ dS[:, t]; G["bs"] += dS[:, t].sum()
        do = dY[:, t] @ p["Wo"].T + dS[:, t, None] * p["Ws"][None]; dht = do[:, :Hd] + dh; dctx = do[:, Hd:] + dctx_n
        dA = np.einsum("bd,btd->bt", dctx, enc) + dcum; denc += al[:, :, None] * dctx[:, None, :]
        de = al * (dA - (al * dA).sum(1, keepdims=True)); G["va"] += np.einsum("bt,bta->a", de, s); ds = de[:, :, None] * p["va"] * (1 - s ** 2)
        dq = ds.sum(1); hcur = oin[:, :Hd]; G["Wq"] += hcur.T @ dq; dht = dht + dq @ p["Wq"].T
        dmem += ds; G["ba"] += ds.sum((0, 1)); G["Wl"] += f.reshape(B * Tc, -1).T @ ds.reshape(B * Tc, -1); dfl = ds @ p["Wl"].T
        dcl, dKf, _ = conv_bwd(dfl, fcols, p["Kf"], KL, 1); G["Kf"] += dKf; dcum = (0 * dcum if "no_cum_grad" in BUGS else dcum) + dcl[:, :, 0]
        dx, dh, dc, dw, dbb = cell_bwd(p["dw"], lc, dht, dc, p["p2b"].shape[0] + D); G["dw"] += dw; G["db"] += dbb
        dctx_n = dx[:, P:]; da2 = dx[:, :P] * (1 if "no_mask_bwd" in BUGS else m2) * (a2 > 0); G["p2w"] += p1.T @ da2; G["p2b"] += da2.sum(0)
        da1 = (da2 @ p["p2w"].T) * m1 * (a1 > 0); G["p1w"] += prev.T @ da1; G["p1b"] += da1.sum(0)
    G["Wm"] += enc.reshape(B * Tc, -1).T @ dmem.reshape(B * Tc, -1); denc += dmem @ p["Wm"].T
    X, c1, h1, a1, c2, h2, a2, cf, cb = ec; He = p["lfb"].shape[0] // 4; C = h2.shape[2]
    dh2f, G["lfw"], G["lfb"] = lstm_seq_bwd(p["lfw"], cf, denc[:, :, :He], False, C); dh2b, G["lbw"], G["lbb"] = lstm_seq_bwd(p["lbw"], cb, denc[:, :, He:], True, C)
    d = (dh2f + dh2b) * cm[..., None] * (a2 > 0); d, G["c2w"], G["c2b"] = conv_bwd(d, c2, p["c2w"], K, h1.shape[2])
    d = d * cm[..., None] * (a1 > 0); d, G["c1w"], G["c1b"] = conv_bwd(d, c1, p["c1w"], K, X.shape[2]); np.add.at(G["emb"], txt, d * cm[..., None])
    return L, G, aux


def synth(p, txt, cm, r, M, max_steps=80, K=5, KL=9, force_steps=None):
    """free-running decode, no dropout, own previous frame fed back, stop when sigmoid(stop) > 0.5 (per utterance; others keep running)."""
    B, Tc = txt.shape; Hd = p["db"].shape[0] // 4; D = p["Wm"].shape[0]; nPost = sum(1 for k in p if k.startswith("n") and k.endswith("w"))
    enc, _ = encode(p, txt, cm, K); mem = enc @ p["Wm"]; h = np.zeros((B, Hd), enc.dtype); c = np.zeros_like(h); ctx = np.zeros((B, D), enc.dtype); cum = np.zeros((B, Tc), enc.dtype)
    prev = np.zeros((B, M), enc.dtype); Ys = []; ALs = []; stop_at = np.full(B, -1)
    for t in range(force_steps or max_steps):
        p2 = np.maximum(np.maximum(prev @ p["p1w"] + p["p1b"], 0) @ p["p2w"] + p["p2b"], 0); h, c, _ = cell_fwd(p["dw"], p["db"], np.concatenate([p2, ctx], 1), h, c)
        f, _ = conv_fwd(cum[:, :, None], p["Kf"], None, KL); s = np.tanh((h @ p["Wq"])[:, None] + mem + f @ p["Wl"] + p["ba"]); al = softmax_masked(s @ p["va"], cm)
        ctx = np.einsum("bt,btd->bd", al, enc); oin = np.concatenate([h, ctx], 1); y = oin @ p["Wo"] + p["bo"]; cum = cum + al; prev = y[:, -M:]
        Ys.append(y); ALs.append(al); st = sig(oin @ p["Ws"] + p["bs"][0]); stop_at = np.where((stop_at < 0) & (st > 0.5), t, stop_at)
        if not force_steps and (stop_at >= 0).all(): break
    pre = np.stack(Ys, 1).reshape(B, -1, M); post, _ = postnet(p, pre, nPost, K); return pre, post, np.stack(ALs, 1), stop_at
