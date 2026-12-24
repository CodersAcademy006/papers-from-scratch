"""
MNIST classifier: fixed 2x2 avg-pool (28x28 -> 196) -> Linear(196,D)+ReLU stem -> block -> Linear(D,10) head, softmax CE.
Block (mode):
  adjoint   ODE block on [0,1], gradients by the adjoint method (O(1) memory in steps)
  backprop  same ODE block, gradients by exact backprop through the unrolled solver (the paper's RK-Net)
  resnet    K untied residual blocks z <- z + f_k(z, k/K) with the same f architecture, h = 1 (paper's ResNet)
All backward passes are hand written. Adam is hand written.
"""
import numpy as np
from odeint import Field, solve, adjoint_grad, backprop_grad, NFE_PER_STEP


def pool(X):  # (N,784) -> (N,196)
    return X.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(len(X), 196)


class Net:
    def __init__(self, mode, solver="rk4", K=2, D=64, H=64, seed=0):
        self.mode, self.solver, self.K, self.D = mode, solver, K, D
        rng = np.random.default_rng(seed)
        self.F = Field(D, H)
        self.Ws = rng.standard_normal((196, D)) * np.sqrt(2.0 / 196); self.bs = np.zeros(D)
        n_blocks = K if mode == "resnet" else 1
        self.th = [self.F.init(rng, scale=0.5) for _ in range(n_blocks)]
        self.Wh = rng.standard_normal((D, 10)) * np.sqrt(1.0 / D); self.bh = np.zeros(10)
        self.params = [self.Ws, self.bs, *self.th, self.Wh, self.bh]
        self.stored_floats = 0  # floats held between forward and backward by the block
        self.last_fwd_nfe = self.last_bwd_nfe = 0

    def n_params(self):
        return int(sum(p.size for p in self.params))

    def n_ode_params(self):
        return int(sum(p.size for p in self.th))

    # ---- block forward / backward ----
    def block_forward(self, z0, K=None, keep=True):
        K = K or self.K
        if self.mode == "resnet":
            zs = [z0]
            for k in range(K):
                zs.append(zs[-1] + self.F.f(self.th[k], zs[-1], k / K))
            self.cache = zs
            self.stored_floats = z0.size * (K + 1)
            return zs[-1]
        if self.mode == "backprop" and keep:
            z1, traj = solve(self.F, self.th[0], z0, 0.0, 1.0, K, self.solver, keep=True)
            self.cache = traj
            self.stored_floats = z0.size * (K + 1)
            return z1
        z1 = solve(self.F, self.th[0], z0, 0.0, 1.0, K, self.solver)
        self.cache = z1
        self.stored_floats = z0.size  # adjoint keeps only z(t1)
        return z1

    def block_backward(self, a1):
        """returns dL/dz0 and list of dL/dtheta (one per block)."""
        K = self.K
        if self.mode == "resnet":
            a, gs = a1, [None] * K
            for k in range(K - 1, -1, -1):
                dz, gs[k] = self.F.vjp(self.th[k], self.cache[k], k / K, a)
                a = a + dz
            return a, gs
        if self.mode == "backprop":
            a0, g = backprop_grad(self.F, self.th[0], self.cache, a1, 0.0, 1.0, K, self.solver)
        else:
            _, a0, g = adjoint_grad(self.F, self.th[0], self.cache, a1, 0.0, 1.0, K, self.solver)
        return a0, [g]

    # ---- full model ----
    def forward(self, X, K=None):
        self.X = X
        self.pre = X @ self.Ws + self.bs
        self.z0 = np.maximum(self.pre, 0.0)
        n0 = self.F.nfe
        self.z1 = self.block_forward(self.z0, K)
        self.last_fwd_nfe = self.F.nfe - n0
        return self.z1 @ self.Wh + self.bh

    def loss_grads(self, X, y):
        logits = self.forward(X)
        m = logits - logits.max(1, keepdims=True)
        lse = np.log(np.exp(m).sum(1))
        loss = float((lse - m[np.arange(len(y)), y]).mean())
        p = np.exp(m - lse[:, None]); acc = float((logits.argmax(1) == y).mean())
        dl = p; dl[np.arange(len(y)), y] -= 1.0; dl /= len(y)
        gWh, gbh = self.z1.T @ dl, dl.sum(0)
        n0, v0 = self.F.nfe, self.F.nvjp
        a0, gs = self.block_backward(dl @ self.Wh.T)
        self.last_bwd_nfe = (self.F.nfe - n0) + (self.F.nvjp - v0)  # f-evals + vjp-evals (each costs ~1 f)
        dpre = a0 * (self.pre > 0)
        grads = [self.X.T @ dpre, dpre.sum(0), *gs, gWh, gbh]
        return loss, acc, grads

    def evaluate(self, X, y, K=None, bs=2000):
        L, C, n0 = 0.0, 0, self.F.nfe
        nb = 0
        for i in range(0, len(X), bs):
            lg = self.forward(X[i:i + bs], K)
            m = lg - lg.max(1, keepdims=True)
            L += float((np.log(np.exp(m).sum(1)) - m[np.arange(len(lg)), y[i:i + bs]]).sum())
            C += int((lg.argmax(1) == y[i:i + bs]).sum()); nb += 1
        return L / len(X), C / len(X), (self.F.nfe - n0) / nb


class Adam:
    def __init__(self, params, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, lr=None):
        self.t += 1
        lr = lr or self.lr
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)
