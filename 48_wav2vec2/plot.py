"""Figures + markdown table from logs. usage: python plot.py PRETRAIN_NAME DOWN_NAME [OUT_TAG]  (e.g. pre_local down_local local)"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pre, down = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else pre
R = [json.loads(l) for l in open(f"logs/{pre}.jsonl")]; col = lambda k: ([r["step"] for r in R if k in r], [r[k] for r in R if k in r])
fig, ax = plt.subplots(2, 4, figsize=(19, 8)); ax = ax.ravel()
for i, (ks, t) in enumerate([(["lm", "val_loss"], "contrastive loss (chance = ln 11 = 2.40)"), (["ld"], "diversity loss L_d (min = -ln V = -3.69 / V)"), (["acc", "val_acc"], "contrastive accuracy (chance 0.09)"),
                              (["ppl"], "code perplexity (max G*V)"), (["tau", "lr"], "gumbel tau, lr"), (["grad_norm", "gn_conv", "gn_ctx", "gn_quant"], "grad norms"), (["probe_acc"], "10-shot-ish ridge probe on val (6/class)"), (["margin", "feat_std"], "cos margin pos-neg, feature std")]):
    for k in ks:
        x, yv = col(k)
        if x: ax[i].plot(x, yv, label=k, marker="o" if len(x) < 15 else None)
    ax[i].set_title(t, fontsize=9); ax[i].legend(fontsize=7); ax[i].set_xlabel("step")
    if i == 5: ax[i].set_yscale("log")
plt.tight_layout(); plt.savefig(f"figures/pretrain_{tag}.png", dpi=110); plt.close()
import glob
D = [r for f in sorted(glob.glob(f"logs/{down}.json")) for r in json.load(open(f))["rows"]]; down = down.replace("*", "all"); ns = sorted({r["n"] for r in D}); arms = [k for k in D[0] if k.startswith(("probe_", "ft_")) and not k.endswith(("_lam", "_curve"))]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); tab = ["| labels/class | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)]
for arm in arms:
    m = [np.mean([r[arm] for r in D if r["n"] == n]) for n in ns]; s = [np.std([r[arm] for r in D if r["n"] == n]) for n in ns]
    ax[0].errorbar(ns, m, s, marker="o", capsize=3, label=arm, ls="-" if "pre" in arm else "--")
ax[0].set_xscale("log"); ax[0].set_xlabel("labelled clips per class"); ax[0].set_ylabel("test accuracy (12 classes, chance 0.083)"); ax[0].legend(fontsize=8); ax[0].set_title("pretrained vs random init, mean +- std over seeds")
for n in ns: tab.append(f"| {n} | " + " | ".join(f"{np.mean([r[a] for r in D if r['n'] == n]):.3f} +- {np.std([r[a] for r in D if r['n'] == n]):.3f}" for a in arms) + " |")
for arm in [a for a in arms if a.startswith("ft_")]:
    c = [r[arm + "_curve"] for r in D if r["n"] == max(ns)]; ax[1].plot([p["step"] for p in c[0]], np.mean([[p["loss"] for p in cc] for cc in c], 0), label=arm + f" (n={max(ns)})")
ax[1].set_title("fine-tune training loss"); ax[1].set_xlabel("step"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"figures/downstream_{tag}.png", dpi=110); open(f"logs/{down}_table.md", "w").write("\n".join(tab) + "\n"); print("\n".join(tab))
