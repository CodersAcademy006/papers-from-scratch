"""Policy-value net in numpy with a hand-written backward. Dense ResNet trunk:
h0 = relu(x W0 + b0); per block: h = relu(h + relu(h A + a) B + c); policy logits = h Wp + bp;
value = tanh(relu(h Wv1 + bv1) Wv2 + bv2). Loss (paper Eq. 1): mean (z - v)^2 - mean pi . log p + c * sum ||W||^2 (weights only)."""
import warnings
import numpy as np

# numpy 2.x + macOS Accelerate raises spurious divide/overflow/invalid FP flags on finite matmuls (results are finite and gradcheck passes at 1e-8)
warnings.filterwarnings("ignore", message=".*encountered in matmul")


class Net:
    def __init__(s, din=84, h=128, nb=2, hv=32, na=7, seed=0):
        r = np.random.default_rng(seed)
        he = lambda i, o, k=1.0: r.normal(0, k * np.sqrt(2.0 / i), (i, o))
        s.nb, s.bug = nb, None  # bug: negative-control switch used only by test_gradcheck
        s.p = {"W0": he(din, h), "b0": np.zeros(h)}
        for k in range(nb):
            s.p.update({f"A{k}": he(h, h), f"a{k}": np.zeros(h), f"B{k}": he(h, h, 0.3), f"c{k}": np.zeros(h)})
        s.p.update({"Wp": he(h, na, 0.1), "bp": np.zeros(na), "Wv1": he(h, hv), "bv1": np.zeros(hv), "Wv2": he(hv, 1, 0.1), "bv2": np.zeros(1)})

    def weights(s):  # names of weight matrices (the L2 term skips biases, which are lower-case)
        return [k for k in s.p if k[0].isupper()]

    def forward(s, X):
        p = s.p
        z0 = X @ p["W0"] + p["b0"]; h = np.maximum(z0, 0)
        blocks = []
        for k in range(s.nb):
            za = h @ p[f"A{k}"] + p[f"a{k}"]; ar = np.maximum(za, 0)
            zs = h + ar @ p[f"B{k}"] + p[f"c{k}"]
            blocks.append((h, za, ar, zs)); h = np.maximum(zs, 0)
        logits = h @ p["Wp"] + p["bp"]
        zv = h @ p["Wv1"] + p["bv1"]; u = np.maximum(zv, 0)
        v = np.tanh(u @ p["Wv2"] + p["bv2"])[:, 0]
        return logits, v, (X, z0, blocks, h, zv, u)

    def loss_grads(s, X, pi, z, c):
        """Returns (total, parts dict, grads dict). pi: (B,A) target distribution, z: (B,) outcome for the player to move."""
        p, B = s.p, len(X)
        logits, v, (X, z0, blocks, h, zv, u) = s.forward(X)
        lg = logits - logits.max(1, keepdims=True)
        logp = lg - np.log(np.exp(lg).sum(1, keepdims=True)); sm = np.exp(logp)
        Lp = -(pi * logp).sum(1).mean(); Lv = ((z - v) ** 2).mean()
        Ll2 = c * sum((p[k] ** 2).sum() for k in s.weights())
        g = {}
        dl = (sm - pi) / B
        dpre = 2 * (v - z) / B * (1 if s.bug == "no_tanh_grad" else (1 - v ** 2))
        g["Wv2"] = u.T @ dpre[:, None]; g["bv2"] = np.array([dpre.sum()])
        dzv = (dpre[:, None] * p["Wv2"].T) * (zv > 0)
        g["Wv1"] = h.T @ dzv; g["bv1"] = dzv.sum(0)
        g["Wp"] = h.T @ dl; g["bp"] = dl.sum(0)
        dh = dzv @ p["Wv1"].T + dl @ p["Wp"].T
        for k in reversed(range(s.nb)):
            hin, za, ar, zs = blocks[k]
            dzs = dh * (zs > 0)
            g[f"B{k}"] = ar.T @ dzs; g[f"c{k}"] = dzs.sum(0)
            dza = (dzs @ p[f"B{k}"].T) * (za > 0)
            g[f"A{k}"] = hin.T @ dza; g[f"a{k}"] = dza.sum(0)
            dh = dza @ p[f"A{k}"].T + (0 if s.bug == "no_skip_grad" else dzs)  # skip path gradient
        dz0 = dh * (z0 > 0)
        g["W0"] = X.T @ dz0; g["b0"] = dz0.sum(0)
        for k in s.weights():
            g[k] = g[k] + 2 * c * p[k]
        return Lp + Lv + Ll2, dict(value=Lv, policy=Lp, l2=Ll2, entropy=-(sm * logp).sum(1).mean()), g

    def predict(s, x):
        """Single position -> (logits (A,), value). Used inside MCTS."""
        logits, v, _ = s.forward(x[None])
        return logits[0], float(v[0])


class Adam:
    def __init__(s, net, lr=1e-3, b1=0.9, b2=0.999):
        s.net, s.lr, s.b1, s.b2, s.t = net, lr, b1, b2, 0
        s.m = {k: np.zeros_like(v) for k, v in net.p.items()}; s.v = {k: np.zeros_like(v) for k, v in net.p.items()}

    def step(s, g):
        s.t += 1
        for k, w in s.net.p.items():
            s.m[k] = s.b1 * s.m[k] + (1 - s.b1) * g[k]; s.v[k] = s.b2 * s.v[k] + (1 - s.b2) * g[k] ** 2
            w -= s.lr * (s.m[k] / (1 - s.b1 ** s.t)) / (np.sqrt(s.v[k] / (1 - s.b2 ** s.t)) + 1e-8)
