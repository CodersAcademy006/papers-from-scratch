"""Figures and tables from logs/. python figures.py <tag>   (tag = local | kaggle | smoke)"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAMS = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
GAMMAS = [0.96, 0.99, 0.995]
COL = plt.cm.viridis(np.linspace(0.05, 0.9, 6))


def load_runs(tag, env):
    runs = {}
    for f in glob.glob(f"logs/{tag}_{env}_g*_l*_s*.json"):
        H = json.load(open(f)); c = H["config"]
        runs.setdefault((c["gamma"], c["lam"]), []).append(H)
    return runs


def smooth(y, k=3):
    y = np.asarray(y, float)
    return np.array([np.nanmean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))])


def curves(tag, env):
    runs = load_runs(tag, env)
    if not runs:
        return
    gammas = sorted({g for g, _ in runs}); lams = sorted({l for _, l in runs})
    fig, axs = plt.subplots(1, len(gammas), figsize=(5 * len(gammas), 3.8), sharey=True, squeeze=False)
    for ax, g in zip(axs[0], gammas):
        for i, l in enumerate(lams):
            if (g, l) not in runs:
                continue
            n = min(len(h["ep_return_mean"]) for h in runs[(g, l)])
            Y = np.array([smooth(h["ep_return_mean"][:n]) for h in runs[(g, l)]]); x = runs[(g, l)][0]["env_steps"][:n]
            m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
            ax.plot(x, m, color=COL[i * 5 // max(1, len(lams) - 1)] if len(lams) > 1 else COL[0], label=f"lam={l}")
            ax.fill_between(x, m - s, m + s, color=COL[i * 5 // max(1, len(lams) - 1)] if len(lams) > 1 else COL[0], alpha=0.12)
        ax.set_title(f"{env} gamma={g}"); ax.set_xlabel("env steps"); ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("episode return (train, 3-iter smooth), mean +- std over seeds"); axs[0][-1].legend(fontsize=8)
    n_seeds = len(next(iter(runs.values())))
    fig.suptitle(f"Vanilla PG + GAE, lambda sweep ({n_seeds} seeds per cell)"); fig.tight_layout(); fig.savefig(f"figures/{tag}_{env}_curves.png", dpi=130); plt.close(fig)
    # heatmaps: mean return of the last 5 iterations, and area under the curve
    fin = np.full((len(gammas), len(lams)), np.nan); auc = fin.copy(); sd = fin.copy()
    for i, g in enumerate(gammas):
        for j, l in enumerate(lams):
            if (g, l) in runs:
                f5 = [np.nanmean(h["ep_return_mean"][-5:]) for h in runs[(g, l)]]; a = [np.nanmean(h["ep_return_mean"]) for h in runs[(g, l)]]
                fin[i, j], sd[i, j], auc[i, j] = np.mean(f5), np.std(f5), np.mean(a)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, M, t in zip(axs, [fin, auc], ["final return (last 5 iters)", "mean return over training (area under curve)"]):
        im = ax.imshow(M, aspect="auto", cmap="viridis"); ax.set_xticks(range(len(lams)), lams); ax.set_yticks(range(len(gammas)), gammas)
        ax.set_xlabel("lambda"); ax.set_ylabel("gamma"); ax.set_title(f"{env}: {t}"); plt.colorbar(im, ax=ax)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w", fontsize=8)
    fig.tight_layout(); fig.savefig(f"figures/{tag}_{env}_heatmap.png", dpi=130); plt.close(fig)
    with open(f"logs/{tag}_{env}_table.md", "w") as f:
        f.write(f"{env} ({tag}): final return (mean of last 5 iters), mean +- std over seeds; n seeds = {n_seeds}\n\n| gamma \\ lambda | " + " | ".join(map(str, lams)) + " |\n|---|" + "---|" * len(lams) + "\n")
        for i, g in enumerate(gammas):
            f.write(f"| {g} | " + " | ".join(f"{fin[i, j]:.0f} +- {sd[i, j]:.0f}" for j in range(len(lams))) + " |\n")
    # diagnostics vs lambda at gamma=0.99 (or the first gamma): advantage scale, explained variance
    g = 0.99 if 0.99 in gammas else gammas[0]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for key, ax, t in zip(["adv_raw_std", "v_explained_var", "grad_norm_pi"], axs, ["std of raw advantage (before normalisation)", "value explained variance", "policy grad norm"]):
        for i, l in enumerate(lams):
            if (g, l) in runs:
                n = min(len(h[key]) for h in runs[(g, l)]); ax.plot(np.nanmean([h[key][:n] for h in runs[(g, l)]], 0), color=COL[i * 5 // max(1, len(lams) - 1)] if len(lams) > 1 else COL[0], label=f"lam={l}")
        ax.set_title(t); ax.set_xlabel("iteration"); ax.grid(alpha=0.3)
    axs[0].set_yscale("log"); axs[2].set_yscale("log"); axs[0].legend(fontsize=7); fig.suptitle(f"{env}, gamma={g}"); fig.tight_layout()
    fig.savefig(f"figures/{tag}_{env}_diagnostics.png", dpi=130); plt.close(fig)


def study(tag):
    f = f"logs/{tag}_estimator_study.json"
    if not os.path.exists(f):
        return
    D = json.load(open(f)); R = D["results"]; meta = D["meta"]
    gammas = sorted({r["gamma"] for r in R}); quals = ["rough", "fitted"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7))
    for qi, q in enumerate(quals):
        for ci, (key, t) in enumerate([("cbias_rms", "action-centred bias (RMS, noise-corrected)"), ("bias_rms", "raw bias vs A_ref (RMS, noise-corrected)"),
                                       ("std", "estimator std at fixed (s,a)"), ("rmse", "RMSE = sqrt(centred bias^2 + var)")]):
            ax = axs[qi][ci]
            for g in gammas:
                rr = sorted([r for r in R if r["gamma"] == g and r["quality"] == q], key=lambda r: r["lam"])
                ax.plot(range(len(rr)), [r[key] for r in rr], "o-", label=f"gamma={g}")
            lamlabels = [r["lam"] for r in sorted([r for r in R if r["gamma"] == gammas[0] and r["quality"] == q], key=lambda r: r["lam"])]
            ax.set_xticks(range(len(lamlabels)), lamlabels); ax.set_xlabel("lambda"); ax.set_title(f"{q} V: {t}", fontsize=9); ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=8)
    fig.suptitle(f"GAE bias-variance on CartPole ({meta['n_states']} states x 2 actions, K={meta['K']}, K_ref={meta['K_ref']}, policy mean len {meta['policy_mean_len']:.0f})")
    fig.tight_layout(); fig.savefig(f"figures/{tag}_estimator_bias_variance.png", dpi=130); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, q in zip(axs, quals):
        for g in gammas:
            rr = sorted([r for r in R if r["gamma"] == g and r["quality"] == q], key=lambda r: r["lam"])
            ax.plot([r["std"] for r in rr], [r["cbias_rms"] for r in rr], "o-", label=f"gamma={g}")
            if g == gammas[len(gammas) // 2]:
                for r in rr:
                    ax.annotate(str(r["lam"]), (r["std"], r["cbias_rms"]), fontsize=8)
        ax.set_xlabel("estimator std"); ax.set_ylabel("action-centred bias (RMS)"); ax.set_title(f"{q} V (value RMSE {rr[0]['value_rmse']:.1f})"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Bias-variance frontier, points labelled with lambda"); fig.tight_layout(); fig.savefig(f"figures/{tag}_estimator_frontier.png", dpi=130); plt.close(fig)
    with open(f"logs/{tag}_estimator_table.md", "w") as f:
        f.write(f"Estimator study ({tag}): states={meta['n_states']} K={meta['K']} K_ref={meta['K_ref']} H={meta['H']} policy_len={meta['policy_mean_len']:.1f} rollouts_hitting_H={meta['frac_rollouts_hitting_H']:.3f}\n\n| V | gamma | lambda | centred bias RMS | raw bias RMS | std | RMSE |\n|---|---|---|---|---|---|---|\n")
        for r in sorted(R, key=lambda r: (r["quality"], r["gamma"], r["lam"])):
            f.write(f"| {r['quality']} | {r['gamma']} | {r['lam']} | {r['cbias_rms']:.2f} | {r['bias_rms']:.2f} | {r['std']:.2f} | {r['rmse']:.2f} |\n")


def gradcheck():
    if not os.path.exists("logs/gradcheck.json"):
        return
    D = json.load(open("logs/gradcheck.json"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    epss = sorted({r["eps"] for r in D["gradcheck"]})
    axs[0].loglog(epss, [max(r["median_rel_err"] for r in D["gradcheck"] if r["eps"] == e) for e in epss], "o-", label="worst tensor median")
    axs[0].loglog(epss, [max(r["max_rel_err"] for r in D["gradcheck"] if r["eps"] == e) for e in epss], "s--", label="worst single coordinate")
    axs[0].set_xlabel("eps"); axs[0].set_ylabel("relative error"); axs[0].set_title("policy+value loss gradcheck (float64), eps sweep"); axs[0].legend(); axs[0].grid(alpha=0.3, which="both")
    e = [max(r["recursion_vs_direct"], r["recursion_vs_kstep"]) for r in D["recursion"]]
    axs[1].semilogy(range(len(e)), np.maximum(e, 1e-17), "o"); axs[1].set_title("GAE recursion vs direct sum vs k-step mixture (18 pairs)")
    axs[1].set_xlabel("(gamma, lambda) pair index"); axs[1].set_ylabel("max abs diff"); axs[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("figures/gradcheck_summary.png", dpi=130); plt.close(fig)


def make_all(tag):
    os.makedirs("figures", exist_ok=True)
    for env in ["cartpole", "acrobot"]:
        curves(tag, env)
    study(tag); gradcheck()


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else "local")
