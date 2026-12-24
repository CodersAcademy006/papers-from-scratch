"""Neural Turing Machine (Graves, Wayne, Danihelka 2014), numpy only, hand-written backward through time. float64.

Per step t (batch B): controller input z = [x_t, r_{t-1}, h_{t-1}]; controller (LSTM or feedforward tanh) -> h_t;
heads read their parameters from h_t: P = h_t Wp + bp. Write head: content addressing (cosine similarity, key strength beta),
interpolation gate g, circular shift distribution s over {-1,0,+1}, sharpening gamma>=1 (Sec. 3.3.1-3.3.2), then
M_t = M_{t-1} * (1 - w e) + w a (erase then add, Eq. 3-4). Read head addresses the UPDATED memory M_t, r_t = sum_i w(i) M_t(i) (Eq. 2).
Output y_t = W_o [h_t, r_t] + b_o (logits, sigmoid + binary cross-entropy on the masked output phase).
model kinds: ctrl='lstm' (NTM, LSTM controller), ctrl='ff' (NTM, feedforward controller), mem=False (plain LSTM, no memory, no heads).

BUG is a set of names that deliberately break one piece of the backward pass (used only by the negative controls in test_gradcheck.py)."""
import numpy as np

BUG = set()
EPS_N = 1e-6   # inside the norms of the cosine similarity
EPS_W = 1e-8   # inside the sharpening power so that d/dgamma log(w~) is finite when w~ = 0


def sig(x): return 1 / (1 + np.exp(-x))
def softplus(x): return np.logaddexp(0, x)
def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def addr_fwd(Mem, wprev, kk, braw, graw, sraw, gamraw):
    """Mem (B,N,M), wprev (B,N), kk (B,M), braw/graw/gamraw (B,1), sraw (B,3). Returns w (B,N) and the cache."""
    beta = softplus(braw)
    kn = np.sqrt((kk ** 2).sum(1, keepdims=True) + EPS_N)
    Mn = np.sqrt((Mem ** 2).sum(2) + EPS_N)
    a = np.einsum("bnm,bm->bn", Mem, kk)
    sim = a / (Mn * kn)
    wc = softmax(beta * sim)
    g = sig(graw)
    wg = g * wc + (1 - g) * wprev
    s = softmax(sraw)
    wt = s[:, 0:1] * np.roll(wg, -1, 1) + s[:, 1:2] * wg + s[:, 2:3] * np.roll(wg, 1, 1)   # shift by d=-1,0,+1
    gam = 1 + softplus(gamraw)
    wp = (wt + EPS_W) ** gam
    S = wp.sum(1, keepdims=True)
    w = wp / S
    return w, (Mem, wprev, kk, braw, graw, sraw, gamraw, beta, kn, Mn, sim, wc, g, wg, s, wt, gam, wp, S, w)


def addr_bwd(dw, c):
    """Returns dMem, dwprev, dk, dbraw, dgraw, dsraw, dgamraw."""
    Mem, wprev, kk, braw, graw, sraw, gamraw, beta, kn, Mn, sim, wc, g, wg, s, wt, gam, wp, S, w = c
    # sharpen
    dwp = (dw - (dw * w).sum(1, keepdims=True)) / S
    dwt = dwp * gam * (wt + EPS_W) ** (gam - 1)
    dgam = (dwp * wp * np.log(wt + EPS_W)).sum(1, keepdims=True)
    dgamraw = 0 * dgam if "no_dgam" in BUG else dgam * sig(gamraw)
    # shift
    ds = np.stack([(dwt * np.roll(wg, -1, 1)).sum(1), (dwt * wg).sum(1), (dwt * np.roll(wg, 1, 1)).sum(1)], 1)
    dwg = s[:, 0:1] * np.roll(dwt, 1, 1) + s[:, 1:2] * dwt + s[:, 2:3] * np.roll(dwt, -1, 1)
    dsraw = np.zeros_like(ds) if "no_shift" in BUG else s * (ds - (ds * s).sum(1, keepdims=True))
    # interpolation
    dg = (dwg * (wc - wprev)).sum(1, keepdims=True)
    dgraw = dg * g * (1 - g)
    dwc = dwg * g
    dwprev = dwg * (1 - g)
    # content
    dz = wc * (dwc - (dwc * wc).sum(1, keepdims=True))
    dbeta = (dz * sim).sum(1, keepdims=True)
    dbraw = dbeta * sig(braw)
    dsim = dz * beta
    da = dsim / (Mn * kn)
    dMn = -dsim * sim / Mn
    dkn = -(dsim * sim).sum(1, keepdims=True) / kn
    dMem = da[:, :, None] * kk[:, None, :] + (dMn / Mn)[:, :, None] * Mem
    dk = np.einsum("bn,bnm->bm", da, Mem) + dkn * kk / kn
    return dMem, dwprev, dk, dbraw, dgraw, dsraw, dgamraw


class NTM:
    def __init__(self, dx, dy, ctrl="lstm", mem=True, H=100, N=128, M=20, seed=0):
        r = np.random.default_rng(seed)
        self.dx, self.dy, self.ctrl, self.mem, self.H, self.N, self.M = dx, dy, ctrl, mem, H, N, (M if mem else 0)
        M_ = self.M
        zin = dx + M_ + (H if ctrl == "lstm" else 0)
        u = lambda *s, sc: r.uniform(-sc, sc, s)
        out = 4 * H if ctrl == "lstm" else H
        self.p = {"Wc": u(zin, out, sc=1 / np.sqrt(zin)), "bc": np.zeros(out)}
        if ctrl == "lstm": self.p["bc"][H:2 * H] = 1.0   # forget-gate bias 1
        if mem:
            self.p["Wp"] = u(H, 4 * M + 12, sc=0.5 / np.sqrt(H)); self.p["bp"] = np.zeros(4 * M + 12)
        self.p["Wo"] = u(H + M_, dy, sc=1 / np.sqrt(H + M_)); self.p["bo"] = np.zeros(dy)
        self.M0 = np.full((N, M_), 1e-2) if mem else None   # ponytail: fixed constant initial memory (paper: learned bias)

    def n_params(self): return sum(v.size for v in self.p.values())

    def forward(self, X):
        p, H, M, N = self.p, self.H, self.M, self.N
        T, B, _ = X.shape
        h = np.zeros((B, H)); c = np.zeros((B, H)); r = np.zeros((B, M))
        Mem = np.broadcast_to(self.M0, (B, N, M)).copy() if self.mem else None
        wr = np.zeros((B, N)); wr[:, 0] = 1; ww = wr.copy()
        Y = np.empty((T, B, self.dy)); steps = []
        for t in range(T):
            z = np.concatenate([X[t]] + ([r] if self.mem else []) + ([h] if self.ctrl == "lstm" else []), 1)
            a = z @ p["Wc"] + p["bc"]
            st = {"z": z, "cprev": c}
            if self.ctrl == "lstm":
                i, f, o, gg = sig(a[:, :H]), sig(a[:, H:2 * H]), sig(a[:, 2 * H:3 * H]), np.tanh(a[:, 3 * H:])
                c = f * c + i * gg; tc = np.tanh(c); h = o * tc
                st.update(i=i, f=f, o=o, g=gg, tc=tc)
            else:
                h = np.tanh(a); st["h"] = h
            st["hh"] = h
            if self.mem:
                P = h @ p["Wp"] + p["bp"]
                o0 = M + 6
                rd, wd = P[:, :o0], P[:, o0:2 * o0]
                e, ad = sig(P[:, 2 * o0:2 * o0 + M]), np.tanh(P[:, 2 * o0 + M:])
                w_w, cw = addr_fwd(Mem, ww, wd[:, :M], wd[:, M:M + 1], wd[:, M + 1:M + 2], wd[:, M + 2:M + 5], wd[:, M + 5:M + 6])
                Mprev = Mem
                Mem = Mprev * (1 - w_w[:, :, None] * e[:, None, :]) + w_w[:, :, None] * ad[:, None, :]
                w_r, cr = addr_fwd(Mem, wr, rd[:, :M], rd[:, M:M + 1], rd[:, M + 1:M + 2], rd[:, M + 2:M + 5], rd[:, M + 5:M + 6])
                r = np.einsum("bn,bnm->bm", w_r, Mem)
                st.update(Mprev=Mprev, Mem=Mem, e=e, ad=ad, ww=w_w, wr=w_r, cw=cw, cr=cr, r=r)
                ww, wr = w_w, w_r
            st["ho"] = np.concatenate([h, r], 1) if self.mem else h
            Y[t] = st["ho"] @ p["Wo"] + p["bo"]
            steps.append(st)
        self.steps = steps
        return Y

    def loss_grads(self, X, Yt, mask):
        """Masked binary cross-entropy summed over steps and bits, averaged over the batch (nats per sequence)."""
        p, H, M, N = self.p, self.H, self.M, self.N
        T, B, _ = X.shape
        Y = self.forward(X)
        m = mask[:, :, None]
        L = float((m * (softplus(Y) - Yt * Y)).sum() / B)
        dY = m * (sig(Y) - Yt) / B
        G = {k: np.zeros_like(v) for k, v in p.items()}
        dh_n = np.zeros((B, H)); dc_n = np.zeros((B, H)); dr_n = np.zeros((B, M))
        dMem = np.zeros((B, N, M)) if self.mem else None
        dwr_n = np.zeros((B, N)); dww_n = np.zeros((B, N))
        o0 = M + 6
        for t in range(T - 1, -1, -1):
            st = self.steps[t]
            G["Wo"] += st["ho"].T @ dY[t]; G["bo"] += dY[t].sum(0)
            dho = dY[t] @ p["Wo"].T
            dh = dho[:, :H] + dh_n
            if self.mem:
                dr = dho[:, H:] + dr_n
                dP = np.zeros((B, 4 * M + 12))
                # read head: r = sum w_r Mem
                dwr = np.einsum("bnm,bm->bn", st["Mem"], dr) + dwr_n
                dMem = dMem + st["wr"][:, :, None] * dr[:, None, :]
                dM_a, dwr_prev, dk, db, dg, ds, dgm = addr_bwd(dwr, st["cr"])
                dMem = dMem + dM_a
                dP[:, :M], dP[:, M:M + 1], dP[:, M + 1:M + 2], dP[:, M + 2:M + 5], dP[:, M + 5:M + 6] = dk, db, dg, ds, dgm
                # write: Mem = Mprev (1 - w e) + w a
                w_w, e, ad, Mprev = st["ww"], st["e"], st["ad"], st["Mprev"]
                dww = (dMem * (ad[:, None, :] - Mprev * e[:, None, :])).sum(2)
                de = -(dMem * Mprev * w_w[:, :, None]).sum(1)
                dad = (dMem * w_w[:, :, None]).sum(1)
                dMprev = dMem * (1 - w_w[:, :, None] * e[:, None, :])
                # write weights of step t also feed step t+1's write head as w_prev: that gradient is dww_n
                dM_b2, dww_prev2, dk2, db2, dg2, ds2, dgm2 = addr_bwd(dww + dww_n, st["cw"])
                dMprev = dMprev + dM_b2
                dP[:, o0:o0 + M], dP[:, o0 + M:o0 + M + 1], dP[:, o0 + M + 1:o0 + M + 2] = dk2, db2, dg2
                dP[:, o0 + M + 2:o0 + M + 5], dP[:, o0 + M + 5:o0 + M + 6] = ds2, dgm2
                dP[:, 2 * o0:2 * o0 + M] = de * e * (1 - e)
                dP[:, 2 * o0 + M:] = dad * (1 - ad ** 2)
                G["Wp"] += st["hh"].T @ dP; G["bp"] += dP.sum(0)
                dh = dh + dP @ p["Wp"].T
                dMem = np.zeros_like(dMprev) if "no_memcarry" in BUG else dMprev
                dwr_n, dww_n = dwr_prev, dww_prev2
            # controller
            if self.ctrl == "lstm":
                i, f, o, gg, tc = st["i"], st["f"], st["o"], st["g"], st["tc"]
                dc = dc_n + dh * o * (1 - tc ** 2)
                da = np.concatenate([dc * gg * i * (1 - i), dc * st["cprev"] * f * (1 - f), dh * tc * o * (1 - o), dc * i * (1 - gg ** 2)], 1)
                dc_n = dc * f
            else:
                da = dh * (1 - st["h"] ** 2)
            G["Wc"] += st["z"].T @ da; G["bc"] += da.sum(0)
            dz = da @ p["Wc"].T
            dr_n = dz[:, self.dx:self.dx + M] if self.mem else dr_n
            dh_n = dz[:, self.dx + M:] if self.ctrl == "lstm" else np.zeros((B, H))
        return L, G, Y

    def head_stats(self):
        """Per-batch mean of interpretable head quantities over the whole sequence (for logging)."""
        if not self.mem: return {}
        M = self.M; out = {}
        for nm, key in (("r", "cr"), ("w", "cw")):
            cs = [st[key] for st in self.steps]
            out[f"{nm}_gate_g"] = float(np.mean([c[12].mean() for c in cs]))
            out[f"{nm}_beta"] = float(np.mean([c[7].mean() for c in cs]))
            out[f"{nm}_gamma"] = float(np.mean([c[16].mean() for c in cs]))
            out[f"{nm}_shift_m1"] = float(np.mean([c[14][:, 0].mean() for c in cs]))
            out[f"{nm}_shift_0"] = float(np.mean([c[14][:, 1].mean() for c in cs]))
            out[f"{nm}_shift_p1"] = float(np.mean([c[14][:, 2].mean() for c in cs]))
            out[f"{nm}_entropy"] = float(np.mean([-(c[19] * np.log(c[19] + 1e-12)).sum(1).mean() for c in cs]))
        out["mem_norm"] = float(np.mean([np.linalg.norm(st["Mem"], axis=(1, 2)).mean() for st in self.steps]))
        out["erase_mean"] = float(np.mean([st["e"].mean() for st in self.steps]))
        return out


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, clip=10.0):
        self.p, self.lr, self.b1, self.b2, self.clip, self.t = params, lr, b1, b2, clip, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, G):
        gn = float(np.sqrt(sum((g ** 2).sum() for g in G.values())))
        sc = min(1.0, self.clip / (gn + 1e-12))   # ponytail: global-norm clip 10 (paper clips each derivative to [-10,10])
        self.t += 1
        for k in self.p:
            g = G[k] * sc
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g; self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            self.p[k] -= self.lr * (self.m[k] / (1 - self.b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - self.b2 ** self.t)) + 1e-8)
        return gn
