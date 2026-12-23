"""LSTM exactly as the 1997 paper's Appendix A.1: memory cell blocks with input and output gates, NO forget gate,
s(t) = s(t-1) + y_in(t) * g(net_c(t)), y_c = y_out * h(s), g in [-2,2], h in [-1,1], gates logistic.
Output layer sees memory cells only, no output bias. Truncated gradient (A.1.2): partials of the cell and gate
net inputs wrt y(t-1) are zero; error only travels back through the cell state (the constant error carousel)."""
import numpy as np


def sig(x): return 1 / (1 + np.exp(-x))
def g_fn(x): return 4 * sig(x) - 2
def h_fn(x): return 2 * sig(x) - 1


class LSTM:
    def __init__(self, n_in, n_out, blocks, size, out_bias, seed=0, wr=0.2):
        r = np.random.default_rng(seed)
        self.nb, self.sz = blocks, size
        self.C = blocks * size
        self.H = self.C + 2 * blocks
        D = n_in + self.H
        u = lambda *s: r.uniform(-wr, wr, s)
        self.p = {"Wc": u(self.C, D), "Win": u(blocks, D), "bin": u(blocks), "Wout": u(blocks, D),
                  "bout": np.array([out_bias(b) for b in range(blocks)], float), "Wo": u(n_out, self.C)}
        self.blk = np.repeat(np.arange(blocks), size)  # cell -> block

    def n_weights(self): return sum(v.size for v in self.p.values())

    def forward(self, X, zfix=None, keep=True):
        """X (T,n_in). Returns outputs (T,n_out). zfix: precomputed z_prev per step (for the stop-gradient gradcheck)."""
        p, T = self.p, len(X)
        h = np.zeros(self.H); s = np.zeros(self.C)
        cache = []
        Y = np.empty((T, p["Wo"].shape[0]))
        for t in range(T):
            z = np.concatenate([X[t], h]) if zfix is None else zfix[t]
            yin = sig(p["Win"] @ z + p["bin"]); yout = sig(p["Wout"] @ z + p["bout"])
            nc = p["Wc"] @ z
            s = s + yin[self.blk] * g_fn(nc)
            yc = yout[self.blk] * h_fn(s)
            Y[t] = sig(p["Wo"] @ yc)
            h = np.concatenate([yc, yin, yout])
            if keep: cache.append((z, yin, yout, nc, s.copy(), yc))
        self.cache = cache
        return Y

    def loss_grads(self, X, T_, zfix=None):
        Y = self.forward(X, zfix)
        L = 0.5 * ((Y - T_) ** 2).sum()
        p = self.p
        G = {k: np.zeros_like(v) for k, v in p.items()}
        Ds = np.zeros(self.C)
        for t in range(len(X) - 1, -1, -1):
            z, yin, yout, nc, s, yc = self.cache[t]
            dk = (Y[t] - T_[t]) * Y[t] * (1 - Y[t])
            G["Wo"] += np.outer(dk, yc)
            dyc = p["Wo"].T @ dk
            hs = h_fn(s); gn = g_fn(nc)
            dyout = np.bincount(self.blk, dyc * hs, self.nb)
            dno = dyout * yout * (1 - yout)
            Ds = Ds + dyc * yout[self.blk] * (1 - hs ** 2) / 2          # CEC: error flows back unscaled
            dnc = Ds * yin[self.blk] * (4 - gn ** 2) / 4
            dyin = np.bincount(self.blk, Ds * gn, self.nb)
            dni = dyin * yin * (1 - yin)
            G["Wc"] += np.outer(dnc, z); G["Win"] += np.outer(dni, z); G["Wout"] += np.outer(dno, z)
            G["bin"] += dni; G["bout"] += dno
        return L, G, Y
