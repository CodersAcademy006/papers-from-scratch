"""Figures + results table from logs/*.json. usage: python plots.py"""
import json, glob, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob("logs/*.json")) if "smoke" not in f and "summary" not in f}
order = [n for n in ["dense", "moe4", "moe16", "moe64", "moe4_nobal", "moe16_nobal", "moe64_nobal"] if n in R]; os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in order:
    h = R[n]["history"]; ax[0].plot([r["epoch"] for r in h], [r["val_ppl"] for r in h], "--" if "nobal" in n else "-", marker="o", ms=3, label=n)
ax[0].set(xlabel="epoch", ylabel="val perplexity", title="Validation perplexity", yscale="log"); ax[0].legend(fontsize=7)
w = np.arange(len(order)); ax[1].bar(w, [R[n]["test_ppl"] for n in order], color=["gray" if n == "dense" else ("C1" if "nobal" in n else "C0") for n in order])
ax[1].set_xticks(w, order, rotation=45, ha="right", fontsize=8); ax[1].set(ylabel="test perplexity", title="Test perplexity (best-val checkpoint)")
for i, n in enumerate(order): ax[1].text(i, R[n]["test_ppl"], f"{R[n]['test_ppl']:.1f}", ha="center", va="bottom", fontsize=7)
plt.tight_layout(); plt.savefig("figures/perplexity.png", dpi=130); plt.close()
moes = [n for n in order if n != "dense"]
if moes:
    fig, ax = plt.subplots(2, max(3, (len(moes) + 1) // 2), figsize=(13, 6), squeeze=False); ax = ax.ravel()
    for a_, n in zip(ax, moes):
        u = np.array(R[n]["test_util"]); a_.bar(range(len(u)), np.sort(u)[::-1], color="C1" if "nobal" in n else "C0"); a_.axhline(1 / len(u), color="k", lw=.7, ls=":")
        a_.set_title(f"{n}  imp CV {R[n]['test_imp_cv']:.2f}  load CV {R[n]['test_load_cv']:.2f}", fontsize=8); a_.set_xlabel("expert (sorted by use)"); a_.set_ylabel("share of routed tokens")
    for a_ in ax[len(moes):]: a_.axis("off")
    plt.tight_layout(); plt.savefig("figures/expert_utilisation.png", dpi=130); plt.close()
    fig, ax = plt.subplots(figsize=(7, 4)); xs = [4, 16, 64]; wd = 0.2
    for j, (suf, lab) in enumerate([("", "importance CV, balanced"), ("_nobal", "importance CV, no balance")]):
        ax.bar(np.arange(3) + j * wd - 0.3 + 0.0, [R.get(f"moe{e}{suf}", {}).get("test_imp_cv", 0) for e in xs], wd, label=lab)
    for j, (suf, lab) in enumerate([("", "load CV (hard), balanced"), ("_nobal", "load CV (hard), no balance")]):
        ax.bar(np.arange(3) + (j + 2) * wd - 0.3, [R.get(f"moe{e}{suf}", {}).get("test_load_cv", 0) for e in xs], wd, label=lab)
    ax.set_xticks(range(3), [f"{e} experts" for e in xs]); ax.set(ylabel="CV (std/mean) on test set", title="Balance of importance and load"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/cv_balance.png", dpi=130); plt.close()
    fig, ax = plt.subplots(figsize=(9, 3.5)); M = np.zeros((len(moes), 64)); M[:] = np.nan
    for i, n in enumerate(moes): u = np.sort(np.array(R[n]["test_util"]))[::-1]; M[i, :len(u)] = u
    im = ax.imshow(M, aspect="auto", cmap="viridis"); ax.set_yticks(range(len(moes)), moes, fontsize=8); ax.set(xlabel="expert rank (sorted by use)", title="Utilisation heatmap"); plt.colorbar(im, label="token share"); plt.tight_layout(); plt.savefig("figures/utilisation_heatmap.png", dpi=130); plt.close()
rows = ["| run | experts | balance w | params | active FFN params | epochs | val ppl | test ppl | importance CV | load CV (hard) | dead experts |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in order:
    r = R[n]; dead = sum(1 for u in r["test_util"] if u == 0) if r["experts"] > 1 else 0
    rows.append(f"| {n} | {r['experts']} | {r['balance']} | {r['params']} | {r['active_ffn_params']} | {r['epochs']} | {r['val_ppl']:.2f} | {r['test_ppl']:.2f} | {r['test_imp_cv']:.3f} | {r['test_load_cv']:.3f} | {dead} |")
open("logs/results_table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
