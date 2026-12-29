"""Table, the pre-stated checks (issue #125) and figure from logs/meangrad*/ csv files."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_dir = sys.argv[1] if len(sys.argv) > 1 else "logs/meangrad"
MODES, BS = ["none", "batchnorm", "layernorm"], [128, 16, 4]
H = {(m, b): np.array([np.genfromtxt(f"{out_dir}/{m}_bz{b}_s{s}.csv", delimiter=",", skip_header=1) for s in range(3)])
     for m in MODES for b in BS}
E = 2 if out_dir.endswith("_smoke") else 10
assert all(h.shape == (3, E, 4) for h in H.values()), "incomplete runs"
err = {k: 100 * h[:, -3:, 2].mean(1) for k, h in H.items()}   # per seed
out = ["test error %, mean of last 3 epochs, mean +- sample std over 3 seeds | train NLL after epoch 1 | train NLL last epoch",
       "| bz | method | test err % | NLL ep1 | NLL last |", "|---|---|---|---|---|"]
for b in BS:
    for m in MODES:
        e, h = err[m, b], H[m, b]
        out.append(f"| {b} | {m} | {e.mean():.2f} +- {e.std(ddof=1):.2f} | {h[:, 0, 1].mean():.4f} | {h[:, -1, 1].mean():.4f} |")
d4 = err["batchnorm", 4] - err["layernorm", 4]
dl, db = err["layernorm", 4] - err["layernorm", 128], err["batchnorm", 4] - err["batchnorm", 128]
n1l, n1b = H["layernorm", 4][:, 0, 1], H["batchnorm", 4][:, 0, 1]
out += ["", f"check 1: BN - LN at bz4 per seed {np.round(d4, 2).tolist()}, mean {d4.mean():.2f} (need >= 0.5, all > 0): "
        f"{'PASS' if d4.mean() >= 0.5 and (d4 > 0).all() else 'MISS'}",
        f"check 2: err(bz4) - err(bz128), LN {dl.mean():+.2f}, BN {db.mean():+.2f} (need LN < BN): {'PASS' if dl.mean() < db.mean() else 'MISS'}",
        f"check 3: NLL after epoch 1 at bz4, LN {np.round(n1l, 3).tolist()} BN {np.round(n1b, 3).tolist()} (need LN < BN every seed): "
        f"{'PASS' if (n1l < n1b).all() else 'MISS'}"]
print("\n".join(out))
open(out_dir + "_table.md", "w").write("\n".join(out) + "\n")

fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for j, b in enumerate(BS):
    for m in MODES:
        for i, (col, sc) in enumerate([(1, 1), (2, 100)]):
            v = sc * H[m, b][:, :, col]
            ax[i, j].plot(range(1, E + 1), v.mean(0), label=m); ax[i, j].fill_between(range(1, E + 1), v.min(0), v.max(0), alpha=0.15)
    ax[0, j].set_title(f"batch size {b}"); ax[0, j].set_yscale("log"); ax[1, j].set_xlabel("epoch")
ax[0, 0].set_ylabel("train NLL"); ax[1, 0].set_ylabel("test error %"); ax[0, 0].legend()
fig.suptitle(f"Mean-gradient SGD, {out_dir}, full MNIST, 3 seeds (band: min-max)")
plt.tight_layout(); plt.savefig(f"figures/{out_dir.split(chr(47))[-1]}.png", dpi=150)
