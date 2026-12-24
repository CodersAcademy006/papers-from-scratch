"""Figures + results table from logs/*.json. Arms are grouped by tag prefix (tag = <env>-<arm>-s<seed>)."""
import glob, json, os, re, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True); runs = collections.defaultdict(list)
for f in sorted(glob.glob("logs/*.json")):
    if "smoke" in f or "gradcheck" in f or "probe" in f: continue
    d = json.load(open(f)); m = re.match(r"(.+)-s(\d+)\.json$", f.split("/")[-1])
    if m and d["hist"] and "final_eval" in d: runs[m.group(1)].append(d)
envs = sorted({k.split("-")[0] for k in runs})
col = {"clip0.2": "#2a7f62", "clip0.1": "#7fbf9f", "clip0.3": "#1a5c45", "noclip": "#c0392b", "kl": "#2a5caa", "klfixed": "#8e44ad"}


def curve(rs, key):
    L = min(len(r["hist"]) for r in rs); x = np.array([h["step"] for h in rs[0]["hist"][:L]])
    y = np.array([[h.get(key, np.nan) for h in r["hist"][:L]] for r in rs], float)
    return x, y


def band(ax, rs, key, c, lab):
    x, y = curve(rs, key); ok = ~np.all(np.isnan(y), 0); x, y = x[ok], y[:, ok]
    # forward-fill iterations where no episode ended
    for r in y:
        for i in range(1, len(r)):
            if np.isnan(r[i]): r[i] = r[i - 1]
    m, s = np.nanmean(y, 0), np.nanstd(y, 0); ax.plot(x, m, color=c, label=f"{lab} (n={len(rs)})"); ax.fill_between(x, m - s, m + s, color=c, alpha=.15)


rows = ["| env | arm | seeds | eval mean per seed (greedy, 50 eps) | mean | train return last 5 iters | max clipfrac | mean KL after update |", "|---|---|---|---|---|---|---|---|"]
for env in envs:
    arms = sorted(k for k in runs if k.startswith(env + "-"))
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    for k in arms:
        arm = k[len(env) + 1:]; c = col.get(arm, "#555"); rs = runs[k]
        for ax, key, t in zip(axs.flat, ["ep_ret_mean", "eval_ret_mean", "kl_full", "clipfrac", "entropy", "explained_var"],
                              ["training episode return", "greedy eval return", "KL(old||new) after update", "fraction of ratios outside [1-eps,1+eps]", "policy entropy", "value explained variance"]):
            band(ax, rs, key, c, arm); ax.set_title(t, fontsize=10)
            if key == "kl_full": ax.set_yscale("log")
        fe = [float(np.mean(r["final_eval"])) for r in rs]
        last5 = [np.nanmean([h["ep_ret_mean"] for h in r["hist"][-5:]]) for r in rs]
        rows.append(f"| {env} | {arm} | {len(rs)} | {', '.join('%.0f' % v for v in fe)} | {np.mean(fe):.0f} | {np.mean(last5):.0f} | {max(max(h['clipfrac'] for h in r['hist']) for r in rs):.2f} | {np.mean([np.mean([h['kl_full'] for h in r['hist']]) for r in rs]):.4f} |")
    for ax in axs.flat: ax.set_xlabel("env steps")
    axs.flat[0].legend(fontsize=8); fig.suptitle(f"36 PPO on {env}: clip vs no clip vs KL penalty (mean +- std over seeds)"); plt.tight_layout()
    plt.savefig(f"figures/{env}_ablation.png", dpi=120); plt.close()
open("logs/results_table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
