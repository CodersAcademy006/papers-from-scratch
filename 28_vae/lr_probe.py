"""
Paper Section 5: Adagrad global stepsize chosen from {0.01, 0.02, 0.1} "based on
performance on the training set in the first few iterations". Here: 2 epochs
(1200 steps) at Nz=20, pick the lr with the best TRAIN ELBO. Test set is not used
for the choice. Saves figures/lr_probe.png and logs/lr_probe.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import FIGDIR, LOGDIR, get_args, train

res = {}
for lr in (0.01, 0.02, 0.1):
    a = get_args(["--nz", "20", "--lr", str(lr), "--epochs", "2", "--eval-every", "100",
                  "--tag", f"probe_lr{lr}", "--deadline-sec", "300"])
    _, h = train(a)
    res[lr] = h
best = max(res, key=lambda k: res[k]["train_elbo"][-1])
fig, ax = plt.subplots(figsize=(6, 4))
for lr, h in res.items():
    ax.plot(h["step"], h["train_elbo"], label=f"lr {lr}: final train {h['train_elbo'][-1]:.1f}")
ax.set(xlabel="step", ylabel="train ELBO (nats)", ylim=(-250, -80), title=f"Adagrad lr probe, Nz=20; picked {best}")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGDIR, "lr_probe.png"), dpi=130)
json.dump({"picked": best, "final_train_elbo": {str(k): v["train_elbo"][-1] for k, v in res.items()}},
          open(os.path.join(LOGDIR, "lr_probe.json"), "w"), indent=1)
print("PICKED", best)
