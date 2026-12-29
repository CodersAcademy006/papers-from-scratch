"""Same init, same batch: loss and every gradient under NumPy and CuPy.
Run `XP=numpy python parity.py dump`, then `XP=cupy python parity.py check`, from the same folder."""
import sys
import numpy as onp
from xp import host
from unet import UNet
from ddpm import schedule, loss_and_grads

rng = onp.random.default_rng(0); net = UNet(rng, ch=16, tdim=16)
x0 = onp.tanh(rng.standard_normal((4, 1, 32, 32))).astype(onp.float32); eps = rng.standard_normal(x0.shape).astype(onp.float32)
L = loss_and_grads(net, x0, onp.array([3, 200, 600, 999]), eps, schedule()[2])
G = {n: host(g[k]) for n, _, g, k in net.params()}; G["loss"] = onp.float64(L)
if sys.argv[1] == "dump":
    onp.savez("parity_numpy.npz", **G)
else:
    R = onp.load("parity_numpy.npz")
    worst = max((float(onp.abs(G[k] - R[k]).max() / (onp.abs(R[k]).max() + 1e-8)), k) for k in R.files)
    print("worst relative difference", worst); assert worst[0] < 1e-3
