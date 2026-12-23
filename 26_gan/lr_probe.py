"""
Stability probe: how many iterations until D/G blow up, as a function of learning rate (and
optional max-norm on D). 400 iterations each on real MNIST, no evaluation. Saves
figures/lr_probe.png and logs/lr_probe.log.
"""
import sys, time, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gan
from mnist_data import load_mnist

def run(lr, iters=400, seed=0, deadline=60):
    X = load_mnist()[0][:50000]
    rng = np.random.default_rng(seed)
    G, D = gan.build_G(rng), gan.build_D(rng)
    oD, oG = gan.SGDMomentum(D, lr, 0.5), gan.SGDMomentum(G, lr, 0.5)
    gnD, lossD, t0 = [], [], time.time()
    for i in range(iters):
        xr = X[rng.integers(0, len(X), 100)]
        xf = G.forward(gan.sample_z(rng, 100))
        l = gan.d_loss_and_grads(D, xr, xf)[0]
        gnD.append(oD.grad_norm()); lossD.append(l); oD.step()
        gan.g_loss_and_grads(G, D, gan.sample_z(rng, 100), "nonsat"); oG.step()
        if not np.isfinite(l) or l > 1e4 or time.time() - t0 > deadline:
            break
    return np.array(lossD), np.array(gnD)

if __name__ == "__main__":
    lrs = [0.1, 0.05, 0.02, 0.01, 0.005]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); out = {}
    for lr in lrs:
        l, g = run(lr)
        out[lr] = dict(iters=len(l), final_lossD=float(l[-1]), max_gnD=float(g.max()))
        print(f"lr {lr}: ran {len(l)} iters, final lossD {l[-1]:.3g}, max gnD {g.max():.3g}", flush=True)
        ax[0].plot(np.minimum(l, 20), label=f"lr {lr}"); ax[1].semilogy(g, label=f"lr {lr}")
    ax[0].set_title("D loss (clipped at 20)"); ax[1].set_title("grad norm of D (log)")
    for a in ax: a.set_xlabel("iteration"); a.legend(frameon=False, fontsize=8); a.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("figures/lr_probe.png", dpi=140)
    json.dump(out, open("logs/lr_probe.json", "w"))
