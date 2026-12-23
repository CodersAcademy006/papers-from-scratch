"""
Generative Adversarial Nets (Goodfellow et al., arXiv:1406.2661).

G: z ~ U(-1,1)^zdim -> ReLU -> ReLU -> sigmoid -> 784 pixels in [0,1].
D: 784 -> dropout -> maxout -> dropout -> maxout -> dropout -> linear -> logit.
   D(x) = sigmoid(logit); the sigmoid is folded into the loss (stable softplus form).

Loss gradients are derived here by hand, with logit l and s = sigmoid(l):
  log D = -softplus(-l)        d/dl = 1 - s
  log(1-D) = -softplus(l)      d/dl = -s
  D step (ascend V, so descend L_D = -V):
      L_D = mean softplus(-l_real) + mean softplus(l_fake)
      dL_D/dl_real = -(1 - s_real)/m      dL_D/dl_fake = s_fake/m
  G step, saturating (the paper's Algorithm 1, minimise mean log(1-D(G(z)))):
      L_G = -mean softplus(l_fake)        dL_G/dl_fake = -s_fake/m
  G step, non-saturating (Sec. 3, maximise mean log D(G(z))):
      L_G =  mean softplus(-l_fake)       dL_G/dl_fake = -(1 - s_fake)/m
"""
import numpy as np
import layers
from layers import Linear, Maxout, ReLU, Sigmoid, Dropout, Sequential


def softplus(x):
    return np.logaddexp(0.0, x)


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))  # overflow-free


def build_G(rng, zdim=100, hidden=(1200, 1200), out=784):
    layers, n = [], zdim
    for h in hidden:
        layers += [Linear(n, h, rng), ReLU()]
        n = h
    layers += [Linear(n, out, rng, std=np.sqrt(1.0 / n)), Sigmoid()]
    return Sequential(layers)


def build_D(rng, in_dim=784, units=(240, 240), k=5, keep_in=0.8, keep_hid=0.5):
    layers, n = [Dropout(keep_in, rng)], in_dim
    for u in units:
        layers += [Maxout(n, u, k, rng), Dropout(keep_hid, rng)]
        n = u
    layers += [Linear(n, 1, rng, std=np.sqrt(1.0 / n))]
    return Sequential(layers)


def sample_z(rng, m, zdim=100):
    return rng.uniform(-1.0, 1.0, (m, zdim)).astype(layers.DTYPE)


def d_loss_and_grads(D, x_real, x_fake):
    """One D forward on [real; fake], loss, and backward (fills D.g).
    Returns loss, loss_real, loss_fake, logits_real, logits_fake."""
    m = x_real.shape[0]
    l = D.forward(np.concatenate([x_real, x_fake]))[:, 0]
    lr_, lf = l[:m], l[m:]
    loss_r, loss_f = softplus(-lr_).mean(), softplus(lf).mean()
    dl = np.concatenate([-(1.0 - sigmoid(lr_)), sigmoid(lf)]) / m
    D.backward(dl[:, None])
    return loss_r + loss_f, loss_r, loss_f, lr_, lf


def g_loss_and_grads(G, D, z, mode="nonsat"):
    """z -> G -> D, loss on D's logit, backward through D (its grads are scratch,
    D is not updated here) and into G (fills G.g)."""
    m = z.shape[0]
    x = G.forward(z)
    lf = D.forward(x)[:, 0]
    if mode == "nonsat":
        loss, dl = softplus(-lf).mean(), -(1.0 - sigmoid(lf)) / m
    elif mode == "minimax":
        loss, dl = -softplus(lf).mean(), -sigmoid(lf) / m
    else:
        raise ValueError(mode)
    dx = D.backward(dl[:, None])
    G.backward(dx)
    return loss, lf, x


class SGDMomentum:
    """v <- mu v - lr g ; p <- p + v   (the 'momentum' of Algorithm 1)."""

    def __init__(self, net, lr, momentum):
        self.net, self.lr, self.mu = net, lr, momentum
        self.v = {n: np.zeros_like(p) for n, p, _, _ in net.params()}

    def grad_norm(self):
        return float(np.sqrt(sum((g[k] ** 2).sum() for _, _, g, k in self.net.params())))

    def step(self):
        for n, p, g, k in self.net.params():
            self.v[n] *= self.mu
            self.v[n] -= self.lr * g[k]
            p += self.v[n]


def param_norm(net):
    return float(np.sqrt(sum((p ** 2).sum() for _, p, _, _ in net.params())))
