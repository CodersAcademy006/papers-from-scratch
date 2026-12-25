"""KL-regularised conv autoencoder (the first stage of LDM, paper sec 3.1), numpy, manual backward.
Down factor f=4 (32x32 -> 8x8), latent channels zc. Encoder gives (mu, logvar), z = mu + exp(logvar/2) eps (reparameterisation as in paper 28_vae).
Loss = mean (x - xhat)^2 + kl_w * mean KL(q(z|x) || N(0,I)), the 'KL-reg' variant with a small weight.
ponytail: no perceptual loss and no patch-GAN (paper uses both); plain L2. Ceiling: blurrier reconstructions than the paper's autoencoder."""
import numpy as np
from layers import Conv, Seq
from unet import GN, SiLU


class Up:
    """Nearest-neighbour 2x upsample (same op as unet.Up2, with the (x, train) signature that Seq expects)."""
    def __init__(s): s.p = {}; s.g = {}
    def forward(s, x, train=True): return x.repeat(2, 2).repeat(2, 3)
    def backward(s, dy): N, C, H, W = dy.shape; return dy.reshape(N, C, H // 2, 2, W // 2, 2).sum((3, 5))


def cv(ci, co, st, rng, dt, k=3): return Conv(ci, co, k, st, k // 2, rng, float(np.sqrt(2.0 / (ci * k * k))), dt)


class AE:
    def __init__(s, rng, zc=4, c1=16, c2=32, dtype=np.float32, kl_w=1e-4):
        s.zc, s.kl_w = zc, kl_w
        s.enc = Seq([cv(1, c1, 1, rng, dtype), GN(c1, 8, dtype), SiLU(), cv(c1, c2, 2, rng, dtype), GN(c2, 8, dtype), SiLU(),
                     cv(c2, c2, 2, rng, dtype), GN(c2, 8, dtype), SiLU(), cv(c2, 2 * zc, 1, rng, dtype)])
        s.dec = Seq([cv(zc, c2, 1, rng, dtype), GN(c2, 8, dtype), SiLU(), Up(), cv(c2, c2, 1, rng, dtype), GN(c2, 8, dtype), SiLU(),
                     Up(), cv(c2, c1, 1, rng, dtype), GN(c1, 8, dtype), SiLU(), cv(c1, 1, 1, rng, dtype)])

    def params(s): return [(f"enc.{n}", p, g, k) for n, p, g, k in s.enc.params()] + [(f"dec.{n}", p, g, k) for n, p, g, k in s.dec.params()]

    def encode(s, x):
        h = s.enc.forward(x); return h[:, :s.zc], h[:, s.zc:]

    def decode(s, z): return s.dec.forward(z)

    def loss_and_grads(s, x, eps):
        """Returns (rec_mse, kl_mean). Gradients land in each layer's .g."""
        mu, lv = s.encode(x); z = mu + np.exp(0.5 * lv) * eps; xh = s.decode(z)
        d = xh - x; rec = float((d ** 2).mean()); n = mu.size
        kl = float((0.5 * (mu ** 2 + np.exp(lv) - 1 - lv)).mean())
        dz = s.dec.backward((2 * d / d.size).astype(x.dtype))
        dmu = dz + s.kl_w * mu / n; dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + s.kl_w * 0.5 * (np.exp(lv) - 1) / n
        s.enc.backward(np.concatenate([dmu, dlv], 1).astype(x.dtype)); return rec, kl
