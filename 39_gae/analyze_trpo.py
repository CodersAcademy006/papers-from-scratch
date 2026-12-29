"""Tables, the pre-stated test (issue #124) and figures from logs/trpo/*.json."""
import json, glob
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_trpo import GAMMAS, LAMS

R = {}
for f in glob.glob("logs/trpo/*.json"):
    d = json.load(open(f)); c = d["config"]
    R.setdefault((c["gamma"], c["lam"]), {})[c["seed"]] = d
curve = lambda k: np.array([R[k][s]["ep_len_mean"] for s in sorted(R[k])])
out = [f"runs: {sum(len(v) for v in R.values())} of {len(GAMMAS) * len(LAMS) * 20}; max mean KL of any step: "
       f"{max(max(d['kl']) for v in R.values() for d in v.values()):.4f}"]
for name, win in [("iterations 16-20", slice(15, 20)), ("iterations 46-50", slice(45, 50))]:
    out += ["", f"return (mean episode length, cap 1000), {name}, mean +- sample std over seeds",
            "| gamma \\ lambda | " + " | ".join(map(str, LAMS)) + " |", "|---" * (len(LAMS) + 1) + "|"]
    for g in GAMMAS:
        v = [curve((g, l))[:, win].mean(1) for l in LAMS]
        out.append(f"| {g} | " + " | ".join(f"{x.mean():.0f} +- {x.std(ddof=1):.0f}" for x in v) + " |")
score = lambda k: curve(k)[:, 15:20].mean(1)
out += ["", "pre-stated test, gamma 0.99, lambda 0.96 against the two ends (one-sided Welch, iterations 16-20):"]
for l in [0.0, 1.0]:
    a, b = score((0.99, 0.96)), score((0.99, l))
    p = stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue
    out.append(f"  vs lambda {l}: {a.mean():.1f} vs {b.mean():.1f}, diff {a.mean() - b.mean():+.1f}, p = {p:.3g} (n={len(a)}, {len(b)})")
best = max(R, key=lambda k: score(k).mean())
out.append(f"best cell at iterations 16-20: gamma {best[0]} lambda {best[1]}: {score(best).mean():.1f}")
print("\n".join(out))
open("logs/trpo_tables.md", "w").write("\n".join(out) + "\n")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
it = np.arange(1, curve((0.99, 0.96)).shape[1] + 1)
for l in LAMS:
    c = curve((0.99, l)); m, se = c.mean(0), c.std(0, ddof=1) / np.sqrt(len(c))
    ax[0].plot(it, m, label=f"lambda {l}"); ax[0].fill_between(it, m - se, m + se, alpha=0.15)
ax[0].set_xlabel("policy iteration"); ax[0].set_ylabel("mean episode length"); ax[0].set_title("gamma 0.99, mean +- s.e., 20 seeds")
ax[0].legend(fontsize=8)
M = np.array([[score((g, l)).mean() for l in LAMS] for g in GAMMAS])
im = ax[1].imshow(M, aspect="auto")
ax[1].set_xticks(range(len(LAMS)), LAMS); ax[1].set_yticks(range(len(GAMMAS)), GAMMAS)
ax[1].set_xlabel("lambda"); ax[1].set_ylabel("gamma"); ax[1].set_title("return, iterations 16-20")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax[1].text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] < M.mean() else "black")
fig.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.savefig("figures/trpo_sweep.png", dpi=150)
