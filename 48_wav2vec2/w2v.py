"""wav2vec 2.0 (Baevski et al. 2020) in numpy with hand-written backward, heavily scaled down.
raw 8 kHz waveform -> 4 strided conv layers (GELU) -> LayerNorm -> [quantiser branch: Gumbel-softmax product quantiser, G groups x V entries]
                                                    \-> linear -> replace masked frames by a learned embedding -> + sinusoidal PE
                                                        -> post-LN transformer (primitives reused from 18_transformer) -> linear -> c_t
contrastive loss on masked frames (positive q_t vs K distractors from other masked frames of the same clip, cosine / kappa)
+ alpha * diversity loss. Downstream: mean-pool c_t -> linear head (linear probe or full fine-tune).
Deliberate shortcuts are marked ponytail:."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
import transformer18 as T18

KS = [10, 8, 4, 4]; SS = [5, 4, 4, 2]   # 8000 samples -> 1599 -> 398 -> 99 -> 48 frames (20 ms hop). ponytail: paper uses 7 layers, stride 320 at 16 kHz.
BUG = ""  # negative controls for the gradcheck: "tau" (drop 1/tau in gumbel backward), "cos" (drop the norm term of the cosine backward), "div" (flip diversity grad sign)
GC = 0.7978845608028654

def frames_out(L):
    for k, s in zip(KS, SS): L = (L - k) // s + 1
    return L

def gelu(x):
    t = np.tanh(GC * (x + 0.044715 * x ** 3)); return 0.5 * x * (1 + t), (x, t)
def gelu_b(dy, c):
    x, t = c; return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * GC * (1 + 3 * 0.044715 * x ** 2))

def init(cfg, seed=0, dtype=np.float32):
    r = np.random.default_rng(seed); g = lambda *s, sc: (r.standard_normal(s) * sc).astype(dtype)
    xav = lambda a, b: g(a, b, sc=np.sqrt(2 / (a + b)))
    C, d, G, V, dq = cfg["C"], cfg["d"], cfg["G"], cfg["V"], cfg["dq"]; P = {}
    cin = 1
    for i, k in enumerate(KS):
        P[f"conv{i}.W"] = g(cin * k, C, sc=np.sqrt(2 / (cin * k))); P[f"conv{i}.b"] = np.zeros(C, dtype); cin = C
    P["fln.g"] = np.ones(C, dtype); P["fln.b"] = np.zeros(C, dtype)
    P["fproj.W"] = xav(C, d); P["fproj.b"] = np.zeros(d, dtype); P["maskemb"] = g(d, sc=0.5)
    for k, v in T18.init(2, 2, d, cfg["h"], cfg["ff"], cfg["L"], seed=seed + 1, dtype=dtype).items():
        if k[0] == "e" and not k.startswith("emb"): P[k] = v  # keep encoder layers only (embeddings and decoder are not used)
    P["cproj.W"] = xav(d, dq); P["cproj.b"] = np.zeros(dq, dtype)
    P["qlog.W"] = xav(C, G * V); P["qlog.b"] = np.zeros(G * V, dtype)
    P["cb"] = g(G, V, dq // G, sc=1.0); P["qproj.W"] = xav(dq, dq); P["qproj.b"] = np.zeros(dq, dtype)
    return P

# ---------------- feature encoder ----------------
def conv_f(P, x):
    x = x[:, :, None]; cs = []
    for i, (k, s) in enumerate(zip(KS, SS)):
        B, L, cin = x.shape; cols = swv(x, k, axis=1)[:, ::s]; Lo = cols.shape[1]; cols = cols.reshape(B, Lo, cin * k)
        y = cols @ P[f"conv{i}.W"] + P[f"conv{i}.b"]; x, gc = gelu(y); cs.append((cols, gc, L, cin, k, s))
    return x, cs
def conv_b(dx, P, cs, G):
    for i in reversed(range(len(KS))):
        cols, gc, L, cin, k, s = cs[i]; dy = gelu_b(dx, gc); B, Lo, C = dy.shape
        G[f"conv{i}.W"] += cols.reshape(-1, cols.shape[-1]).T @ dy.reshape(-1, C); G[f"conv{i}.b"] += dy.reshape(-1, C).sum(0)
        if i == 0: break
        dcols = (dy @ P[f"conv{i}.W"].T).reshape(B, Lo, cin, k); dx = np.zeros((B, L, cin), dy.dtype)
        for j in range(k): dx[:, j:j + s * (Lo - 1) + 1:s, :] += dcols[..., j]

def features(P, X):
    z, cc = conv_f(P, X); zn, lc = T18.ln_f(z, P["fln.g"], P["fln.b"]); return zn, (cc, lc)
def features_b(dzn, P, cache, G):
    cc, lc = cache; dz = T18.ln_b(dzn, lc, G, "fln"); conv_b(dz, P, cc, G)

# ---------------- context network ----------------
def ctx_in(P, zn, mask):  # zn (B,T,C), mask (B,T) bool or None
    pr = zn @ P["fproj.W"] + P["fproj.b"]; d = pr.shape[-1]
    x = pr if mask is None else np.where(mask[..., None], P["maskemb"], pr)
    return x + T18.pos_enc(zn.shape[1], d).astype(pr.dtype)
def ctx_in_b(dx, P, zn, mask, G):
    if mask is not None:
        G["maskemb"] += dx[mask].sum(0); dx = dx * (~mask)[..., None]
    d = dx.shape[-1]; G["fproj.W"] += zn.reshape(-1, zn.shape[-1]).T @ dx.reshape(-1, d); G["fproj.b"] += dx.reshape(-1, d).sum(0)
    return dx @ P["fproj.W"].T
def ctx_f(P, cfg, x, rng):
    T = x.shape[1]; mask = np.ones((1, 1, 1, T), bool); cs = []; p = cfg["drop"] if rng is not None else 0.0
    x, m0 = T18.drop(x, p, rng)
    for l in range(cfg["L"]):
        a, ca = T18.mha_f(P, f"e{l}.sa", x, x, mask, cfg["h"]); a, ma = T18.drop(a, p, rng); y, c1 = T18.ln_f(x + a, P[f"e{l}.ln1.g"], P[f"e{l}.ln1.b"])
        f, cf = T18.ffn_f(P, f"e{l}.ff", y); f, mf = T18.drop(f, p, rng); x, c2 = T18.ln_f(y + f, P[f"e{l}.ln2.g"], P[f"e{l}.ln2.b"]); cs.append((ca, ma, c1, cf, mf, c2))
    return x, (m0, cs)
def ctx_b(dx, P, cfg, cache, G):
    m0, cs = cache
    for l in reversed(range(cfg["L"])):
        ca, ma, c1, cf, mf, c2 = cs[l]; dz = T18.ln_b(dx, c2, G, f"e{l}.ln2")
        dy = dz + T18.ffn_b(T18.dback(dz, mf), P, f"e{l}.ff", cf, G); dz = T18.ln_b(dy, c1, G, f"e{l}.ln1")
        dq, dkv = T18.mha_b(T18.dback(dz, ma), P, f"e{l}.sa", ca, G, cfg["h"]); dx = dz + dq + dkv
    return T18.dback(dx, m0)

# ---------------- masking and distractors ----------------
def mask_spans(B, T, p, M, rng):
    st = rng.random((B, T)) < p; m = np.zeros((B, T), bool)
    for j in range(M): m[:, j:] |= st[:, :T - j]
    for b in np.flatnonzero(m.sum(1) < 2): m[b, rng.integers(0, max(1, T - M)):][:M] = True  # every clip needs >=2 masked frames for a distractor
    return m
def sample_cands(mask, K, rng):
    B, T = mask.shape; qi, cand = [], []
    for b in range(B):
        idx = np.flatnonzero(mask[b]); n = len(idx); r = rng.integers(0, n - 1, (n, K)); r += r >= np.arange(n)[:, None]  # uniform over the other masked frames
        qi.append(b * T + idx); cand.append(b * T + idx[r])
    return np.concatenate(qi), np.concatenate(cand)

# ---------------- pretraining loss ----------------
def sm(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)

def loss_grads(P, cfg, X, seed, tau, grad=True, train=True, mode="hard", ref=None):
    """mode 'hard': straight-through Gumbel (forward one-hot, backward softmax). 'soft': forward softmax (gradcheck). 'ste': y = hard_ref + ys - ys_ref,
    a function whose true derivative at the base point equals the straight-through gradient, so finite differences can verify it."""
    rng = np.random.default_rng(seed); Gn, V, dq, K = cfg["G"], cfg["V"], cfg["dq"], cfg["K"]
    zn, fc = features(P, X); B, T, Cc = zn.shape
    mask = mask_spans(B, T, cfg["pm"], cfg["M"], rng); qi, cand = sample_cands(mask, K, rng)
    u = np.clip(rng.random((B, T, Gn, V)), 1e-9, 1 - 1e-9); gum = -np.log(-np.log(u)).astype(zn.dtype)
    drng = np.random.default_rng(seed + 7) if (train and cfg["drop"] > 0) else None
    # context branch
    x = ctx_in(P, zn, mask); c, cc = ctx_f(P, cfg, x, drng); cp = c @ P["cproj.W"] + P["cproj.b"]
    # quantiser branch
    lg = (zn @ P["qlog.W"] + P["qlog.b"]).reshape(B, T, Gn, V); ys = sm((lg + gum) / tau); idx = ys.argmax(-1)
    hard = np.eye(V, dtype=zn.dtype)[idx]
    y = hard if mode == "hard" else ys if mode == "soft" else ref[0] + ys - ref[1]
    qcat = np.einsum("btgv,gvk->btgk", y, P["cb"]).reshape(B, T, dq); q = qcat @ P["qproj.W"] + P["qproj.b"]
    # contrastive
    qf = q.reshape(-1, dq); a = cp.reshape(-1, dq)[qi]; cands = np.concatenate([qf[qi][:, None], qf[cand]], 1)   # (N,K+1,dq)
    cid = (idx * (V ** np.arange(Gn))).sum(-1).reshape(-1); dup = cid[cand] == cid[qi][:, None]
    na = np.sqrt((a ** 2).sum(-1) + 1e-8); nb = np.sqrt((cands ** 2).sum(-1) + 1e-8); cos = np.einsum("nd,nkd->nk", a, cands) / (na[:, None] * nb)
    s = cos / cfg["kappa"]; s[:, 1:][dup] = -1e9
    pr = sm(s); N = len(qi); lm = float(-np.log(pr[:, 0] + 1e-30).mean())
    # diversity: batch-averaged soft assignment per group (no gumbel noise), L_d = 1/(GV) sum_g sum_v pbar log pbar
    p = sm(lg); pbar = p.reshape(-1, Gn, V).mean(0); ld = float((pbar * np.log(pbar + 1e-30)).sum() / (Gn * V))
    loss = lm + cfg["alpha"] * ld
    ent = float(-(pbar * np.log(pbar + 1e-30)).sum(-1).mean()); hu = hard.reshape(-1, Gn, V).mean(0)
    ppl = float(np.exp(-(hu * np.log(hu + 1e-30)).sum(-1)).sum())  # code perplexity, max G*V
    marg = float((cos[:, 0] - cos[:, 1:].mean(1)).mean())
    aux = dict(lm=lm, ld=ld, acc=float((pr.argmax(1) == 0).mean()), ppl=ppl, pbar_ent=ent, feat_std=float(zn.std()), mask_frac=float(mask.mean()), n_mask=N,
               margin=marg, dup_frac=float(dup.mean()), hard=hard, ys=ys, mask=mask)
    if not grad: return loss, aux, None
    G = {k: np.zeros_like(v) for k, v in P.items()}
    ds = pr.copy(); ds[:, 0] -= 1; ds[:, 1:][dup] = 0; ds /= N * cfg["kappa"]            # d loss / d cos
    cs_ = cos
    if BUG == "cos": da = np.einsum("nk,nkd->nd", ds, cands / (na[:, None, None] * nb[..., None]))
    else: da = np.einsum("nk,nkd->nd", ds, cands / (na[:, None, None] * nb[..., None]) - cs_[..., None] * a[:, None] / (na ** 2)[:, None, None])
    dcand = ds[..., None] * (a[:, None] / (na[:, None, None] * nb[..., None]) - cs_[..., None] * cands / (nb ** 2)[..., None])
    dcpf = np.zeros_like(qf); np.add.at(dcpf, qi, da); dcp = dcpf.reshape(B, T, dq)
    dqf = np.zeros_like(qf); np.add.at(dqf, qi, dcand[:, 0]); np.add.at(dqf, cand.reshape(-1), dcand[:, 1:].reshape(-1, dq)); dq_ = dqf.reshape(B, T, dq)
    # context branch backward
    G["cproj.W"] += c.reshape(-1, c.shape[-1]).T @ dcp.reshape(-1, dq); G["cproj.b"] += dcp.reshape(-1, dq).sum(0)
    dx = ctx_b(dcp @ P["cproj.W"].T, P, cfg, cc, G); dzn = ctx_in_b(dx, P, zn, mask, G)
    # quantiser backward
    G["qproj.W"] += qcat.reshape(-1, dq).T @ dq_.reshape(-1, dq); G["qproj.b"] += dq_.reshape(-1, dq).sum(0)
    dqc = (dq_ @ P["qproj.W"].T).reshape(B, T, Gn, dq // Gn)
    G["cb"] += np.einsum("btgv,btgk->gvk", y, dqc); dy = np.einsum("btgk,gvk->btgv", dqc, P["cb"])
    dlg = ys * (dy - (dy * ys).sum(-1, keepdims=True)) / (1.0 if BUG == "tau" else tau)   # softmax backward through (l+g)/tau; hard forward is straight-through
    dpb = (np.log(pbar + 1e-30) + 1) / (Gn * V) / (B * T) * cfg["alpha"] * (-1 if BUG == "div" else 1)
    dlg += p * (dpb[None, None] - (dpb[None, None] * p).sum(-1, keepdims=True))
    dlg = dlg.reshape(B, T, Gn * V); G["qlog.W"] += zn.reshape(-1, Cc).T @ dlg.reshape(-1, Gn * V); G["qlog.b"] += dlg.reshape(-1, Gn * V).sum(0)
    dzn = dzn + dlg @ P["qlog.W"].T
    features_b(dzn, P, fc, G)
    return loss, aux, G

# ---------------- downstream: classification head on mean-pooled context ----------------
def represent(P, cfg, X):
    zn, fc = features(P, X); x = ctx_in(P, zn, None); c, cc = ctx_f(P, cfg, x, None); return c, (zn, fc, cc)
def cls_loss_grads(P, cfg, X, y, seed=0, train=True, grad=True):
    zn, fc = features(P, X); x = ctx_in(P, zn, None); drng = np.random.default_rng(seed) if (train and cfg["drop"] > 0) else None
    c, cc = ctx_f(P, cfg, x, drng); pool = c.mean(1); lg = pool @ P["head.W"] + P["head.b"]; p = sm(lg)
    loss = float(-np.log(p[np.arange(len(y)), y] + 1e-30).mean()); acc = float((lg.argmax(1) == y).mean())
    if not grad: return loss, acc, None
    G = {k: np.zeros_like(v) for k, v in P.items()}; dl = p.copy(); dl[np.arange(len(y)), y] -= 1; dl /= len(y)
    G["head.W"] += pool.T @ dl; G["head.b"] += dl.sum(0); dc = np.repeat((dl @ P["head.W"].T)[:, None] / c.shape[1], c.shape[1], 1)
    dx = ctx_b(dc, P, cfg, cc, G); dzn = ctx_in_b(dx, P, zn, None, G); features_b(dzn, P, fc, G)
    return loss, acc, G

def pooled(P, cfg, X, bs=64):
    return np.concatenate([represent(P, cfg, X[i:i + bs])[0].mean(1) for i in range(0, len(X), bs)])

# ---------------- optimiser ----------------
class Adam:
    def __init__(s, P, b1=0.9, b2=0.98, eps=1e-8, wd=0.0):
        s.m = {k: np.zeros_like(v) for k, v in P.items()}; s.v = {k: np.zeros_like(v) for k, v in P.items()}; s.t = 0; s.b1, s.b2, s.eps, s.wd = b1, b2, eps, wd
    def step(s, P, G, lr, clip=5.0, only=None):
        gn = float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for k, g in G.items() if only is None or k in only)))
        sc = min(1.0, clip / (gn + 1e-12)); s.t += 1
        for k in P:
            if only is not None and k not in only: continue
            g = G[k] * sc; s.m[k] = s.b1 * s.m[k] + (1 - s.b1) * g; s.v[k] = s.b2 * s.v[k] + (1 - s.b2) * g * g
            P[k] -= lr * (s.m[k] / (1 - s.b1 ** s.t)) / (np.sqrt(s.v[k] / (1 - s.b2 ** s.t)) + s.eps) + lr * s.wd * P[k]
        return gn
def lr_at(step, total, peak, warm):
    return peak * step / warm if step < warm else peak * max(0.02, (total - step) / max(1, total - warm))

def ridge_probe(Ftr, ytr, Fte, yte, lam=10.0, ret_pred=False):
    """Linear probe = ridge regression onto one-hot targets on standardised features (closed form). ponytail: not logistic regression, fine for a probe."""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; A = (Ftr - mu) / sd; B = (Fte - mu) / sd; K = int(max(ytr.max(), yte.max())) + 1
    Y = np.eye(K)[ytr] - 1.0 / K; A1 = np.c_[A, np.ones(len(A))]; R = lam * np.eye(A1.shape[1]); R[-1, -1] = 0
    Wt = np.linalg.solve(A1.T @ A1 + R, A1.T @ Y); pred = (np.c_[B, np.ones(len(B))] @ Wt).argmax(1)
    return pred if ret_pred else float((pred == yte).mean())
