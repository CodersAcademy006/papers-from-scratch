"""numba port of lstm.rtrl (same equations, A.17-A.25), about 100x faster, so variants and many seeds are affordable.
Flags: online=False applies the summed truncated gradient once per sequence; ce=True uses a cross-entropy output
error (NOT the paper: it is a labelled ablation of the saturating squared error)."""
import numpy as np
from numba import njit


@njit(cache=False)
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=False)
def run_seq(Wc, Win, Wout, bi, bo, Wo, X, T, L, size, lr, learn, online, ce):
    """One sequence of L symbol ids X, target ids T. Returns outputs (L,7). Weights change in place if learn."""
    C, D = Wc.shape
    nb = Win.shape[0]
    n_in = D - C - 2 * nb
    n_out = Wo.shape[0]
    z = np.zeros(D); s = np.zeros(C); h = np.zeros(C + 2 * nb)
    yin = np.zeros(nb); yout = np.zeros(nb); yc = np.zeros(C); hs = np.zeros(C); gn = np.zeros(C)
    dSc = np.zeros((C, D)); dSi = np.zeros((C, D)); dSb = np.zeros(C)
    Y = np.zeros((L, n_out)); dk = np.zeros(n_out); es = np.zeros(C); eib = np.zeros(nb); dno = np.zeros(nb)
    Gc = np.zeros((C, D)); Gi = np.zeros((nb, D)); Go = np.zeros((nb, D)); Gk = np.zeros((n_out, C))
    gbi = np.zeros(nb); gbo = np.zeros(nb)
    for t in range(L):
        for j in range(n_in):
            z[j] = 0.0
        z[X[t]] = 1.0
        for j in range(C + 2 * nb):
            z[n_in + j] = h[j]
        for b in range(nb):
            a = bi[b]; o = bo[b]
            for j in range(D):
                a += Win[b, j] * z[j]; o += Wout[b, j] * z[j]
            yin[b] = sig(a); yout[b] = sig(o)
        for c in range(C):
            b = c // size
            n = 0.0
            for j in range(D):
                n += Wc[c, j] * z[j]
            gn[c] = 4.0 * sig(n) - 2.0
            s[c] += yin[b] * gn[c]
            hs[c] = 2.0 * sig(s[c]) - 1.0
            yc[c] = yout[b] * hs[c]
        for k in range(n_out):
            a = 0.0
            for c in range(C):
                a += Wo[k, c] * yc[c]
            Y[t, k] = sig(a)
        if learn:
            for c in range(C):
                b = c // size
                fc = yin[b] * (4.0 - gn[c] ** 2) / 4.0          # A.25
                fi = gn[c] * yin[b] * (1.0 - yin[b])            # A.23
                for j in range(D):
                    dSc[c, j] += fc * z[j]; dSi[c, j] += fi * z[j]
                dSb[c] += fi
            for k in range(n_out):
                err = Y[t, k] - (1.0 if T[t] == k else 0.0)
                dk[k] = err if ce else err * Y[t, k] * (1.0 - Y[t, k])
            for b in range(nb):
                dno[b] = 0.0; eib[b] = 0.0
            for c in range(C):
                b = c // size
                d = 0.0
                for k in range(n_out):
                    d += Wo[k, c] * dk[k]
                es[c] = yout[b] * (1.0 - hs[c] ** 2) / 2.0 * d  # A.21
                dno[b] += d * hs[c]
                eib[b] += es[c] * dSb[c]
            for b in range(nb):
                dno[b] *= yout[b] * (1.0 - yout[b])             # A.19
            for k in range(n_out):
                for c in range(C):
                    Gk[k, c] += dk[k] * yc[c]
            for c in range(C):
                b = c // size
                for j in range(D):
                    Gc[c, j] += es[c] * dSc[c, j]; Gi[b, j] += es[c] * dSi[c, j]
            for b in range(nb):
                for j in range(D):
                    Go[b, j] += dno[b] * z[j]
                gbi[b] += eib[b]; gbo[b] += dno[b]
            if online or t == L - 1:
                for k in range(n_out):
                    for c in range(C):
                        Wo[k, c] -= lr * Gk[k, c]; Gk[k, c] = 0.0
                for c in range(C):
                    for j in range(D):
                        Wc[c, j] -= lr * Gc[c, j]; Gc[c, j] = 0.0
                for b in range(nb):
                    for j in range(D):
                        Win[b, j] -= lr * Gi[b, j]; Gi[b, j] = 0.0
                        Wout[b, j] -= lr * Go[b, j]; Go[b, j] = 0.0
                    bi[b] -= lr * gbi[b]; bo[b] -= lr * gbo[b]
                    gbi[b] = 0.0; gbo[b] = 0.0
        for c in range(C):
            h[c] = yc[c]
        for b in range(nb):
            h[C + b] = yin[b]; h[C + nb + b] = yout[b]
    return Y
