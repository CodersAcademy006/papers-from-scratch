"""fast.run_seq must give the same outputs and the same weights as lstm.rtrl (online) and as the summed gradient."""
import numpy as np
from lstm import LSTM, rtrl
from fast import run_seq
from reber import embedded, onehot, SYM

KEYS = ("Wc", "Win", "Wout", "bin", "bout", "Wo")
for blocks, size in ((4, 1), (3, 2)):
    for online in (True, False):
        a = LSTM(7, 7, blocks, size, lambda b: -(b + 1), seed=1)
        q = {k: a.p[k].copy() for k in KEYS}
        rng = np.random.default_rng(0)
        for _ in range(50):
            s = embedded(rng)
            ids = np.array([SYM.index(c) for c in s])
            X, T = onehot(s[:-1]), onehot(s[1:])
            if online:
                rtrl(a, X, T, 0.5)
            else:
                _, G, _ = rtrl(a, X, T, None)
                for k in KEYS:
                    a.p[k] -= 0.5 * G[k]
            run_seq(*[q[k] for k in KEYS], ids[:-1], ids[1:], len(s) - 1, size, 0.5, True, online, False)
        d = max(np.abs(a.p[k] - q[k]).max() for k in KEYS)
        Y = run_seq(*[q[k] for k in KEYS], ids[:-1], ids[1:], len(s) - 1, size, 0.5, False, True, False)
        dy = np.abs(a.forward(X) - Y).max()
        print(f"{blocks}x{size} online={online}: max weight diff {d:.2e}, output diff {dy:.2e}")
        assert d < 1e-8 and dy < 1e-8
print("PASS")
