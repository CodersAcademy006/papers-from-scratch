"""
Auto-Encoding Variational Bayes (Kingma & Welling 2013), numpy only.

Encoder q(z|x): one tanh hidden layer, Gaussian output (mu, log sigma^2) with a
shared hidden layer (Appendix C.2, eq. 12).
Decoder p(x|z): one tanh hidden layer, Bernoulli output (Appendix C.1, eq. 11).
Objective: SGVB estimator B (eq. 7/10), analytic KL (Appendix B), L=1 sample.

Everything is per-datapoint, in nats. loss = -ELBO averaged over the batch
(+ optional weight decay = MAP with a N(0, I) prior on the weights, scaled by
1/N because the loss is per datapoint).
"""
import numpy as np


def softplus(a):
    return np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))


def sigmoid(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))


class VAE:
    def __init__(self, n_in=784, n_hidden=500, n_z=20, init_sd=0.01, seed=0):
        rng = np.random.default_rng(seed)
        H = n_hidden
        self.n_in, self.n_z = n_in, n_z
        shapes = {
            "W1": (n_in, H), "b1": (H,),          # encoder hidden
            "Wm": (H, n_z), "bm": (n_z,),         # mu
            "Wl": (H, n_z), "bl": (n_z,),         # log sigma^2
            "W2": (n_z, H), "b2": (H,),           # decoder hidden
            "W3": (H, n_in), "b3": (n_in,),       # Bernoulli logits
        }
        # paper: all parameters ~ N(0, 0.01); read as sd = 0.01 (see JOURNAL)
        self.p = {k: rng.normal(0.0, init_sd, size=s) for k, s in shapes.items()}
        self.g = {k: np.zeros(s) for k, s in shapes.items()}
        self.cache = None

    def n_params(self):
        return sum(v.size for v in self.p.values())

    # ---- pieces -----------------------------------------------------
    def encode(self, x):
        p = self.p
        h = np.tanh(x @ p["W1"] + p["b1"])
        return h, h @ p["Wm"] + p["bm"], h @ p["Wl"] + p["bl"]

    def decode_logits(self, z):
        p = self.p
        g = np.tanh(z @ p["W2"] + p["b2"])
        return g, g @ p["W3"] + p["b3"]

    # ---- forward ----------------------------------------------------
    def forward(self, x, eps):
        """Per-datapoint (recon, kl): recon (B,) = -log p(x|z), kl (B, J).
        eps is passed in so gradcheck can hold the noise fixed."""
        h, mu, lv = self.encode(x)
        sig = np.exp(0.5 * lv)
        z = mu + sig * eps                                   # reparameterisation
        g, logits = self.decode_logits(z)
        # -[x log y + (1-x) log(1-y)] with y = sigmoid(logits), stable form
        recon = (softplus(logits) - x * logits).sum(1)
        kl = -0.5 * (1.0 + lv - mu ** 2 - np.exp(lv))        # (B, J), Appendix B
        self.cache = (x, eps, h, mu, lv, sig, z, g, logits)
        return recon, kl

    def loss(self, x, eps, wd=0.0):
        recon, kl = self.forward(x, eps)
        l = float((recon + kl.sum(1)).mean())
        if wd:
            l += 0.5 * wd * sum(float((self.p[k] ** 2).sum()) for k in self.wkeys())
        return l

    @staticmethod
    def wkeys():
        return ("W1", "Wm", "Wl", "W2", "W3")

    # ---- backward ---------------------------------------------------
    def backward(self, wd=0.0):
        """Gradient of mean(-ELBO) (+ wd term) wrt every parameter, into self.g."""
        x, eps, h, mu, lv, sig, z, g, logits = self.cache
        p, G = self.p, self.g
        B = x.shape[0]
        dlogits = (sigmoid(logits) - x) / B                  # d recon / d logits
        G["W3"] = g.T @ dlogits
        G["b3"] = dlogits.sum(0)
        da = (dlogits @ p["W3"].T) * (1 - g ** 2)
        G["W2"] = z.T @ da
        G["b2"] = da.sum(0)
        dz = da @ p["W2"].T
        # z = mu + sig*eps ; KL = -0.5(1 + lv - mu^2 - e^lv)
        dmu = dz + mu / B
        dlv = dz * eps * 0.5 * sig + 0.5 * (np.exp(lv) - 1.0) / B
        G["Wm"] = h.T @ dmu
        G["bm"] = dmu.sum(0)
        G["Wl"] = h.T @ dlv
        G["bl"] = dlv.sum(0)
        dah = (dmu @ p["Wm"].T + dlv @ p["Wl"].T) * (1 - h ** 2)
        G["W1"] = x.T @ dah
        G["b1"] = dah.sum(0)
        if wd:
            for k in self.wkeys():
                G[k] = G[k] + wd * p[k]
        return G

    # ---- generative side -------------------------------------------
    def decode(self, z):
        return sigmoid(self.decode_logits(z)[1])

    def log_joint(self, x, z):
        """log p(z) + log p(x|z) per row (x, z same batch size)."""
        logits = self.decode_logits(z)[1]
        lpx = -(softplus(logits) - x * logits).sum(1)
        lpz = -0.5 * (z ** 2).sum(1) - 0.5 * z.shape[1] * np.log(2 * np.pi)
        return lpz + lpx

    def grad_log_joint_z(self, x, z):
        """grad_z [log p(z) + log p(x|z)] (Appendix D step 1 / Appendix E)."""
        g, logits = self.decode_logits(z)
        dlog = x - sigmoid(logits)                           # d log p(x|z)/d logits
        dz = ((dlog @ self.p["W3"].T) * (1 - g ** 2)) @ self.p["W2"].T
        return dz - z


class Adagrad:
    def __init__(self, params, lr):
        self.lr = lr
        self.h = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        for k in params:
            self.h[k] += grads[k] ** 2
            params[k] -= self.lr * grads[k] / (np.sqrt(self.h[k]) + 1e-8)
