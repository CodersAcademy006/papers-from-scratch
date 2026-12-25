"""Validation of the App. D HMC marginal-likelihood estimator (<60 s on the Mac).
A: linear-Gaussian decoder, exact log p(x) known -> estimate must match (|err| < 0.1 nat mean).
B: real MNIST + trained Nz=3 model: old prior-start without screening (negative control, must be
   far below importance sampling) vs fixed estimator (must agree with importance sampling)."""
import json, os, time
import numpy as np
import marginal_ll as M
from manifold import load_model
from mnist_data import load_mnist
from train import CKDIR, LOGDIR


class LinGauss:
    def __init__(s, D=20, J=3, sig=0.5, seed=0):
        r = np.random.default_rng(seed)
        s.W, s.b, s.sig, s.n_z, s.D = r.normal(size=(J, D)), r.normal(size=D), sig, J, D

    def encode(s, X):                       # exact-ish posterior, used only to start chains
        S = s.W @ s.W.T / s.sig ** 2 + np.eye(s.n_z)
        mu = np.linalg.solve(S, s.W @ ((X - s.b) / s.sig ** 2).T).T
        return None, mu, np.full_like(mu, np.log(1 / S[0, 0]))

    def log_joint(s, x, z):
        r = x - (z @ s.W + s.b)
        return (-0.5 * (z ** 2).sum(1) - 0.5 * s.n_z * np.log(2 * np.pi)
                - 0.5 * (r ** 2).sum(1) / s.sig ** 2 - s.D * (np.log(s.sig) + 0.5 * np.log(2 * np.pi)))

    def grad_log_joint_z(s, x, z):
        return -z + ((x - (z @ s.W + s.b)) / s.sig ** 2) @ s.W.T

    def exact(s, x):
        S = s.W.T @ s.W + s.sig ** 2 * np.eye(s.D)
        d = x - s.b
        return -0.5 * (d * np.linalg.solve(S, d.T).T).sum(1) - 0.5 * np.linalg.slogdet(S)[1] - 0.5 * s.D * np.log(2 * np.pi)


if __name__ == "__main__":
    t0 = time.time()
    m = LinGauss()
    r = np.random.default_rng(1)
    X = m.b + r.normal(size=(8, 3)) @ m.W + 0.5 * r.normal(size=(8, 20))
    est, acc, _, _ = M.estimate(m, X, np.random.default_rng(2), n_burn=100, n_keep=10)
    errA = est - m.exact(X)
    print("A linear-Gaussian: est - exact per image", np.round(errA, 3), "mean abs", np.abs(errA).mean())
    if not os.path.exists(os.path.join(CKDIR, "nz3_h100.npz")):
        print("no nz3_h100 checkpoint, part B skipped"); raise SystemExit(0 if np.abs(errA).mean() < 0.1 else 1)
    mm = load_model("nz3_h100", 3, 100)
    X = load_mnist()[2][:12]
    imp = M.importance_estimate(mm, X, np.random.default_rng(0), K=5000)
    old, _, _, _ = M.estimate(mm, X, np.random.default_rng(0), n_burn=200, n_keep=10, drop_nats=1e9, init="prior")
    new, _, _, nd = M.estimate(mm, X, np.random.default_rng(0), n_burn=200, n_keep=10)
    print("B old (prior start, no screen) - imp mean", (old - imp).mean(), "| fixed - imp mean", (new - imp).mean(),
          "max |gap|", np.abs(new - imp).max(), "chains dropped", nd)
    ok = np.abs(errA).mean() < 0.1 and (old - imp).mean() < -3 and np.abs(new - imp).mean() < 0.5
    json.dump(dict(errA=errA.tolist(), old_minus_imp=(old - imp).tolist(), new_minus_imp=(new - imp).tolist(),
                   passed=bool(ok), sec=time.time() - t0), open(os.path.join(LOGDIR, "validate_hmc.json"), "w"), indent=1)
    print("PASS" if ok else "FAIL", f"{time.time() - t0:.0f}s")
