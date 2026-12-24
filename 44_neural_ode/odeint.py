"""
Neural ODE core (Chen et al. 2018, arXiv:1806.07366), numpy float64, no autodiff.

Field   f(z, t; theta) = W2 tanh(W1 z + w1t * t + b1) + b2     (time enters as an extra input, as in the paper)
  vjp : a^T df/dz and a^T df/dtheta, hand written (needed by the adjoint, Eq. 4/5)
  jvp : df/dz v + df/dtheta u, hand written (used to check vjp via <a, Jv> = <J^T a, v>)
Solvers: fixed-step Euler and RK4 (generic over any array state).
Gradients of L(z(t1)):
  adjoint_grad   Algorithm 1: integrate [z, a, g] backward t1 -> t0 with the SAME solver and step count.
                 Stores nothing but z(t1): O(1) memory in the number of steps.
  backprop_grad  exact reverse-mode through the unrolled solver (stores z at every step: O(K) memory).
The two differ only by discretisation error; they agree as step size -> 0 (that is the point of the paper's claim).
`sign` and `reverse_time` exist only for negative controls in test_gradcheck.py.
"""
import numpy as np


class Field:
    def __init__(self, D, H):
        self.D, self.H = D, H
        self.sizes = [H * D, H, H, D * H, D]  # W1, w1t, b1, W2, b2
        self.n = sum(self.sizes)
        self.nfe = 0  # forward-type evaluations of f
        self.nvjp = 0  # vjp evaluations

    def init(self, rng, scale=1.0):
        D, H = self.D, self.H
        W1 = rng.standard_normal((H, D)) / np.sqrt(D) * scale
        w1t = rng.standard_normal(H) * 0.1 * scale
        W2 = rng.standard_normal((D, H)) / np.sqrt(H) * scale
        return np.concatenate([W1.ravel(), w1t, np.zeros(H), W2.ravel(), np.zeros(D)])

    def unpack(self, th):
        D, H = self.D, self.H
        o = np.cumsum([0] + self.sizes)
        return (th[o[0]:o[1]].reshape(H, D), th[o[1]:o[2]], th[o[2]:o[3]],
                th[o[3]:o[4]].reshape(D, H), th[o[4]:o[5]])

    def f(self, th, z, t):
        self.nfe += 1
        W1, w1t, b1, W2, b2 = self.unpack(th)
        h = np.tanh(z @ W1.T + t * w1t + b1)
        return h @ W2.T + b2

    def vjp(self, th, z, t, a):
        """returns (a^T df/dz  shape of z,  a^T df/dtheta  flat)."""
        self.nvjp += 1
        W1, w1t, b1, W2, b2 = self.unpack(th)
        h = np.tanh(z @ W1.T + t * w1t + b1)
        dpre = (a @ W2) * (1.0 - h * h)
        dz = dpre @ W1
        s = dpre.sum(0)
        g = np.concatenate([(dpre.T @ z).ravel(), s * t, s, (a.T @ h).ravel(), a.sum(0)])
        return dz, g

    def jvp(self, th, z, t, vz, vth):
        W1, w1t, b1, W2, b2 = self.unpack(th)
        dW1, dw1t, db1, dW2, db2 = self.unpack(vth)
        h = np.tanh(z @ W1.T + t * w1t + b1)
        dpre = vz @ W1.T + z @ dW1.T + t * dw1t + db1
        dh = (1.0 - h * h) * dpre
        return dh @ W2.T + h @ dW2.T + db2


# ---------------- fixed-step solvers (generic on arrays) ----------------
def euler_step(fun, y, t, h):
    return y + h * fun(y, t)


def rk4_step(fun, y, t, h):
    k1 = fun(y, t)
    k2 = fun(y + 0.5 * h * k1, t + 0.5 * h)
    k3 = fun(y + 0.5 * h * k2, t + 0.5 * h)
    k4 = fun(y + h * k3, t + h)
    return y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


STEP = {"euler": euler_step, "rk4": rk4_step}
NFE_PER_STEP = {"euler": 1, "rk4": 4}


def solve(F, th, z0, t0, t1, K, solver, keep=False):
    """Forward solve. keep=True also returns the K+1 states (what backprop-through-solver must store)."""
    step, h = STEP[solver], (t1 - t0) / K
    fun = lambda z, t: F.f(th, z, t)
    z, traj = z0, [z0]
    for k in range(K):
        z = step(fun, z, t0 + k * h, h)
        if keep:
            traj.append(z)
    return (z, traj) if keep else z


# ---------------- adjoint method (Algorithm 1) ----------------
def adjoint_grad(F, th, z1, a1, t0, t1, K, solver, sign=-1.0, reverse_time=True):
    """Backward solve of s = [z, a, g] from t1 to t0. Returns (z(t0) reconstructed, dL/dz(t0), dL/dtheta)."""
    B, D = z1.shape
    nz = B * D
    step, h = STEP[solver], (t0 - t1) / K  # negative step
    mirror = (lambda t: t) if reverse_time else (lambda t: t0 + t1 - t)  # control: wrong time labels

    def aug(s, t):
        z, a = s[:nz].reshape(B, D), s[nz:2 * nz].reshape(B, D)
        tt = mirror(t)
        dz = F.f(th, z, tt)
        va, vg = F.vjp(th, z, tt, a)
        return np.concatenate([dz.ravel(), sign * va.ravel(), sign * vg])

    s = np.concatenate([z1.ravel(), a1.ravel(), np.zeros(F.n)])
    for k in range(K):
        s = step(aug, s, t1 + k * h, h)
    return s[:nz].reshape(B, D), s[nz:2 * nz].reshape(B, D), s[2 * nz:]


# ---------------- exact backprop through the unrolled solver ----------------
def backprop_grad(F, th, traj, a1, t0, t1, K, solver):
    """Hand-derived reverse pass of the unrolled Euler / RK4 loop. traj = states from solve(keep=True)."""
    h = (t1 - t0) / K
    a, gth = a1, np.zeros(F.n)
    for k in range(K - 1, -1, -1):
        z, t = traj[k], t0 + k * h
        if solver == "euler":
            dz, g = F.vjp(th, z, t, a * h)
            a, gth = a + dz, gth + g
            continue
        # rk4: recompute stage inputs, then pull cotangents back stage by stage
        k1 = F.f(th, z, t)
        k2 = F.f(th, z + 0.5 * h * k1, t + 0.5 * h)
        k3 = F.f(th, z + 0.5 * h * k2, t + 0.5 * h)
        gk1, gk2, gk3, gk4 = h / 6 * a, h / 3 * a, h / 3 * a, h / 6 * a
        anew = a
        d, g = F.vjp(th, z + h * k3, t + h, gk4); anew = anew + d; gk3 = gk3 + h * d; gth = gth + g
        d, g = F.vjp(th, z + 0.5 * h * k2, t + 0.5 * h, gk3); anew = anew + d; gk2 = gk2 + 0.5 * h * d; gth = gth + g
        d, g = F.vjp(th, z + 0.5 * h * k1, t + 0.5 * h, gk2); anew = anew + d; gk1 = gk1 + 0.5 * h * d; gth = gth + g
        d, g = F.vjp(th, z, t, gk1); anew = anew + d; gth = gth + g
        a = anew
    return a, gth
