"""Citeseer with / without feature dropout, paired over seeds 100-109. Writes logs/fd_summary.md and figures/fd_citeseer.png. Issue #117."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = {c: [json.load(open(HERE / "logs" / f"fd_{c}_s{s}.json")) for s in range(100, 110)] for c in ("citeseer_gat", "citeseer_featdrop")}
acc = {c: np.array([r["result"]["test_acc"] for r in v]) * 100 for c, v in R.items()}
d = acc["citeseer_featdrop"] - acc["citeseer_gat"]
t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
md = ["| Citeseer, seeds 100-109 | test % mean | std | min | max | val % | epochs-cap hits | attn entropy layer 1 |", "|---|---|---|---|---|---|---|---|"]
for c, v in R.items():
    a = acc[c]
    md.append(f"| {c} | {a.mean():.2f} | {a.std():.2f} | {a.min():.1f} | {a.max():.1f} | {100 * np.mean([r['result']['val_acc'] for r in v]):.2f} | "
              f"{sum(r['result']['stop_epoch'] == 1000 for r in v)} | {np.mean([r['result']['attn1_norm_entropy'] for r in v]):.4f} |")
m = acc["citeseer_featdrop"].mean()
md += ["", f"Paired difference (featdrop - baseline): {d.mean():+.2f} points, sample std {d.std(ddof=1):.2f}, paired t = {t:.2f} (df 9), positive in {(d > 0).sum()} of 10 seeds.",
       f"Bar (featdrop mean >= 71.8): {m:.2f} -> {'met' if m >= 71.8 else 'MISSED'}. Paper: 72.5 +- 0.7. std in the table is the population std, as in the earlier tables."]
(HERE / "logs" / "fd_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
fig, ax = plt.subplots(figsize=(6, 4))
for a, b in zip(acc["citeseer_gat"], acc["citeseer_featdrop"]):
    ax.plot([0, 1], [a, b], "o-", color="#4C72B0", alpha=0.6)
ax.axhline(72.5, color="black", lw=1, label="paper 72.5")
ax.axhline(71.8, color="black", ls="--", lw=1, label="bar 71.8")
ax.set_xticks([0, 1], ["without", "with feature dropout"])
ax.set(ylabel="Citeseer test accuracy %", xlim=(-0.3, 1.3))
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "figures" / "fd_citeseer.png", dpi=150)
