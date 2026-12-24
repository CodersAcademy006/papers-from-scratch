"""Sutskever et al. 2014 sequence-to-sequence: stacked LSTM encoder, stacked LSTM decoder initialised with the encoder's final (h, c)
of every layer, softmax over the target vocab, beam search. numpy, batched, manual BPTT. Standard LSTM (forget gate), no peepholes.
Source reversal is a data transform (see train.py --reverse); the model is identical either way. Init U(-0.08, 0.08), as in 3.4."""
import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))


def init(Vs, Vt, E, H, L, seed=0, dtype=np.float32, r=0.08):
    g = np.random.default_rng(seed); u = lambda *s: g.uniform(-r, r, s).astype(dtype)
    p = {"Es": u(Vs, E), "Et": u(Vt, E), "Wo": u(H, Vt), "bo": np.zeros(Vt, dtype)}
    for side in "ed":
        for l in range(L):
            p[f"W{side}{l}"] = u((E if l == 0 else H) + H, 4 * H); p[f"b{side}{l}"] = np.zeros(4 * H, dtype)
    return p


def cell(x, h, c, W, b):
    H = h.shape[1]; xh = np.concatenate([x, h], 1); z = xh @ W + b
    i, f, g, o = sig(z[:, :H]), sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sig(z[:, 3 * H:])
    cn = f * c + i * g; tc = np.tanh(cn); return o * tc, cn, (xh, c, i, f, g, o, tc)


def cell_back(dh, dc, ca, W, G, name):
    xh, c, i, f, g, o, tc = ca; dc = dc + dh * o * (1 - tc ** 2)
    dz = np.concatenate([dc * g * i * (1 - i), dc * c * f * (1 - f), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], 1)
    G["W" + name] += xh.T @ dz; G["b" + name] += dz.sum(0); dxh = dz @ W.T; nx = dxh.shape[1] - dh.shape[1]
    return dxh[:, :nx], dxh[:, nx:], dc * f


def run_stack(p, side, X, mask, hs, cs, caches, L):
    """one time step through L layers; mask (B,1) or None keeps old state where mask==0. returns top h."""
    x = X
    for l in range(L):
        h, c, ca = cell(x, hs[l], cs[l], p[f"W{side}{l}"], p[f"b{side}{l}"])
        if mask is not None: h = mask * h + (1 - mask) * hs[l]; c = mask * c + (1 - mask) * cs[l]
        caches.append(ca); hs[l], cs[l] = h, c; x = h
    return x


def loss_grads(p, src, smask, tin, tout, tmask, L, want_grads=True):
    B, Ts = src.shape; Tt = tin.shape[1]; H = p["Wo"].shape[0]; dt = p["Wo"].dtype
    hs = [np.zeros((B, H), dt) for _ in range(L)]; cs = [np.zeros((B, H), dt) for _ in range(L)]; ec = []; dcache = []
    for t in range(Ts): run_stack(p, "e", p["Es"][src[:, t]], smask[:, t, None], hs, cs, ec, L)
    tops = []; n = tmask.sum(); Ltot = 0.0; dlog = []
    for t in range(Tt):
        top = run_stack(p, "d", p["Et"][tin[:, t]], None, hs, cs, dcache, L); tops.append(top)
        lg = top @ p["Wo"] + p["bo"]; lg -= lg.max(1, keepdims=True); pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        idx = tout[:, t]; m = tmask[:, t]; Ltot -= (np.log(pr[np.arange(B), idx] + 1e-30) * m).sum()
        pr[np.arange(B), idx] -= 1; dlog.append(pr * m[:, None] / n)
    Ltot /= n
    if not want_grads: return Ltot, None
    G = {k: np.zeros_like(v) for k, v in p.items()}; dh = [np.zeros((B, H), dt) for _ in range(L)]; dc = [np.zeros((B, H), dt) for _ in range(L)]
    for t in range(Tt - 1, -1, -1):
        G["Wo"] += tops[t].T @ dlog[t]; G["bo"] += dlog[t].sum(0); dx = dlog[t] @ p["Wo"].T
        for l in range(L - 1, -1, -1):
            dxl, dhp, dcp = cell_back(dh[l] + dx, dc[l], dcache[t * L + l], p[f"Wd{l}"], G, f"d{l}"); dh[l], dc[l] = dhp, dcp; dx = dxl
        np.add.at(G["Et"], tin[:, t], dx)
    for t in range(Ts - 1, -1, -1):
        m = smask[:, t, None]; dx = 0
        for l in range(L - 1, -1, -1):
            tot = dh[l] + dx; dxl, dhp, dcp = cell_back(m * tot, m * dc[l], ec[t * L + l], p[f"We{l}"], G, f"e{l}")
            dh[l] = dhp + (1 - m) * tot; dc[l] = dcp + (1 - m) * dc[l]; dx = dxl
        np.add.at(G["Es"], src[:, t], dx)
    return Ltot, G


def encode_state(p, src, smask, L):
    B = src.shape[0]; H = p["Wo"].shape[0]; dt = p["Wo"].dtype
    hs = [np.zeros((B, H), dt) for _ in range(L)]; cs = [np.zeros((B, H), dt) for _ in range(L)]
    for t in range(src.shape[1]): run_stack(p, "e", p["Es"][src[:, t]], smask[:, t, None], hs, cs, [], L)
    return hs, cs


def greedy(p, src, smask, L, eos=2, bos=1, maxlen=14):
    B = len(src); hs, cs = encode_state(p, src, smask, L); w = np.full(B, bos); out = np.zeros((B, maxlen), int); done = np.zeros(B, bool)
    for t in range(maxlen):
        top = run_stack(p, "d", p["Et"][w], None, hs, cs, [], L); w = (top @ p["Wo"] + p["bo"]).argmax(1)
        out[:, t] = np.where(done, 0, w); done |= w == eos
        if done.all(): break
    return out


def beam(p, src1, sm1, L, k=5, eos=2, bos=1, maxlen=14):
    """beam search for ONE sentence (src1 shape (1,T)); returns best token list. Finished hypotheses compared on raw log-prob (as in the paper)."""
    hs, cs = encode_state(p, src1, sm1, L); hs = [np.repeat(h, 1, 0) for h in hs]; cs = [np.repeat(c, 1, 0) for c in cs]
    hyps = [([], 0.0)]; fin = []
    for t in range(maxlen):
        w = np.array([h[0][-1] if h[0] else bos for h in hyps]); top = run_stack(p, "d", p["Et"][w], None, hs, cs, [], L)
        lg = top @ p["Wo"] + p["bo"]; lg = lg - lg.max(1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        cand = sorted(((hyps[i][1] + lp[i, j], i, j) for i in range(len(hyps)) for j in np.argsort(-lp[i])[:k]), reverse=True)[:k]
        nh, keep = [], []
        for s, i, j in cand:
            if j == eos: fin.append((hyps[i][0], s))
            else: nh.append((hyps[i][0] + [int(j)], s)); keep.append(i)
        if not nh or (len(fin) >= k and max(f[1] for f in fin) > max(h[1] for h in nh)): break
        hs = [h[keep] for h in hs]; cs = [c[keep] for c in cs]; hyps = nh
    return max(fin + hyps, key=lambda x: x[1])[0]
