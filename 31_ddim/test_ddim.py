"""Unit tests for the DDIM schedule algebra and sampler identities (float64 gradcheck of the network is inherited from 30_ddpm/logs/gradcheck.log).
Run: python test_ddim.py"""
import numpy as np
from ddim import tau_seq, sigma, step, sample, encode, slerp, load_net
from ddpm import schedule
from unet import UNet

beta, alpha, abar = schedule(); T = 1000; rng = np.random.default_rng(0)


def test_tau():
    assert (tau_seq(1000) == np.arange(1000)).all(); t = tau_seq(10); assert t[-1] == 999 and len(t) == 10 and (np.diff(t) == 100).all()
    q = tau_seq(50, kind="quadratic"); assert q[-1] == 999 and (np.diff(q) > 0).all()


def test_variance_budget():  # 1-abar_prev-sigma^2 >= 0 for eta in [0,1] on every sub-sequence, and total step variance = 1-abar_prev (marginal preserved)
    for S in (10, 50, 1000):
        tau = tau_seq(S); ap = np.r_[1.0, abar[tau[:-1]]]
        for eta in (0, .2, .5, 1): s = sigma(abar[tau], ap, eta); assert (1 - ap - s ** 2 >= -1e-12).all(), (S, eta)
    assert (sigma(abar[tau_seq(10)], np.r_[1.0, abar[tau_seq(10)[:-1]]], 0) == 0).all()


def test_eta1_is_ddpm_posterior():  # eta=1, S=T: sigma^2 = beta_tilde and mean = DDPM posterior mean (== paper-30 Algorithm 2 mean)
    ap = np.r_[1.0, abar[:-1]]; bt = (1 - ap) / (1 - abar) * beta; assert np.allclose(sigma(abar, ap, 1) ** 2, bt, atol=1e-15)
    for t in (1, 10, 500, 999):
        x = rng.standard_normal((4, 1, 8, 8)); e = rng.standard_normal(x.shape); m = step(x, e, abar[t], abar[t - 1], 1.0, rng=np.random.default_rng(1)) - sigma(abar[t], abar[t - 1], 1) * np.random.default_rng(1).standard_normal(x.shape)
        x0p = (x - np.sqrt(1 - abar[t]) * e) / np.sqrt(abar[t])
        post = np.sqrt(abar[t - 1]) * beta[t] / (1 - abar[t]) * x0p + np.sqrt(alpha[t]) * (1 - abar[t - 1]) / (1 - abar[t]) * x
        alg2 = (x - beta[t] / np.sqrt(1 - abar[t]) * e) / np.sqrt(alpha[t])  # paper 30, Algorithm 2 mean
        assert np.allclose(m, post, atol=1e-10) and np.allclose(m, alg2, atol=1e-10), t


def test_oracle_eps_exact():  # with the true noise as eps, eta=0 recovers x0 exactly for ANY S (the ODE is consistent with the forward marginals)
    class Oracle:
        def __init__(s, x0, e): s.x0, s.e = x0, e
        def forward(s, x, t): return s.e
    x0 = rng.uniform(-1, 1, (3, 1, 8, 8)); e = rng.standard_normal(x0.shape)
    for S in (1, 5, 50):
        xT = np.sqrt(abar[tau_seq(S)[-1]]) * x0 + np.sqrt(1 - abar[tau_seq(S)[-1]]) * e
        assert np.allclose(sample(Oracle(x0, e), xT, S, 0.0, clip=False), x0, atol=1e-10), S


def test_deterministic_and_stochastic():
    net = UNet(np.random.default_rng(3), ch=8); xT = rng.standard_normal((2, 1, 32, 32)).astype(np.float32)
    a, b = sample(net, xT, 5, 0.0), sample(net, xT, 5, 0.0); assert (a == b).all()  # eta=0: same x_T -> same x_0, no rng needed
    c, d = sample(net, xT, 5, 1.0, np.random.default_rng(1)), sample(net, xT, 5, 1.0, np.random.default_rng(2)); assert not np.allclose(c, d)
    assert (sample(net, xT, 5, 1.0, np.random.default_rng(1)) == c).all()


def test_slerp_and_encode_shapes():
    z0, z1 = rng.standard_normal((2, 1, 8, 8)), rng.standard_normal((2, 1, 8, 8))
    assert np.allclose(slerp(z0, z1, 0.0), z0) and np.allclose(slerp(z0, z1, 1.0), z1)
    assert np.allclose(np.linalg.norm(slerp(z0, z0 * 1.0 + 1e-3 * z1, .5).reshape(2, -1), axis=1) / np.linalg.norm(z0.reshape(2, -1), axis=1), 1, atol=1e-2)
    net = UNet(np.random.default_rng(3), ch=8); assert encode(net, z0.astype(np.float32)[:, :, :, :].repeat(4, 2).repeat(4, 3), 3).shape == (2, 1, 32, 32)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
