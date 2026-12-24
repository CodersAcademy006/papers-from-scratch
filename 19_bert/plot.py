"""Figures from logs/*.json (and attn_*.npz). usage: python plot.py [logs_dir] [figures_dir] [name ...]  (default names: main noNSP)"""
import sys, json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ld = sys.argv[1] if len(sys.argv) > 1 else "logs"; fd = sys.argv[2] if len(sys.argv) > 2 else "figures"; names = sys.argv[3:] or ["main", "noNSP"]; os.makedirs(fd, exist_ok=True)
R = {n: json.load(open(f"{ld}/{n}.json")) for n in names if os.path.exists(f"{ld}/{n}.json")}
sm = lambda y, w=10: np.convolve(y, np.ones(w) / w, mode="valid") if len(y) > w else np.asarray(y)
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for n, r in R.items():
    t = r["train_hist"]; s = [x["step"] for x in t]; h = r["hist"]; hs = [x["step"] for x in h]
    c0 = "C%d" % (3 + names.index(n)); ax[0, 0].plot(s[len(s) - len(sm([x["mlm_loss"] for x in t])):], sm([x["mlm_loss"] for x in t]), color=c0, alpha=.5, label=f"{n} train"); ax[0, 0].plot(hs, [x["val_mlm_loss"] for x in h], "o--", color=c0, label=f"{n} val")
    ax[0, 1].plot(hs, [x["val_mlm_acc"] for x in h], "o-", color=c0, label=n); ax[0, 2].plot(hs, [x["val_nsp_acc"] for x in h], "o-", color=c0, label=n)
    ax[1, 0].plot(s, [x["grad_norm"] for x in t], color=c0, label=n); ax[1, 1].plot(s, [x["attn_entropy_last"] for x in t], color=c0, label=n)
    for k, c in (("val_acc_mask", "C0"), ("val_acc_random", "C1"), ("val_acc_keep", "C2")): ax[1, 2].plot(hs, [x[k] for x in h], "o-" if n == names[0] else "x--", color=c, label=f"{n} {k[8:]}")
for a_, t_ in zip(ax.flat, ["MLM loss (train smoothed, val)", "val MLM accuracy", "val NSP accuracy (no-NSP head untrained)", "grad norm (pre-clip)", "last-layer attention entropy (nats)", "val MLM acc by corruption type (80/10/10)"]): a_.set_title(t_); a_.set_xlabel("step"); a_.legend(fontsize=7)
ax[0, 1].axhline(next(iter(R.values()))["result"]["unigram_val_acc"], color="gray", ls=":"); plt.tight_layout(); plt.savefig(f"{fd}/training_curves.png", dpi=110); plt.close()
for n in R:
    p = f"{ld}/attn_{n}.npz"
    if not os.path.exists(p): continue
    z = np.load(p); L = [k for k in z.files if k.startswith("layer")]; tok = list(z["tokens"]); H = z[L[0]].shape[0]
    fig, ax = plt.subplots(len(L), H, figsize=(3 * H, 3 * len(L)), squeeze=False)
    for i, k in enumerate(L):
        for j in range(H): ax[i, j].imshow(z[k][j], cmap="viridis"); ax[i, j].set_title(f"{k} head {j}", fontsize=7); ax[i, j].set_xticks(range(len(tok))); ax[i, j].set_xticklabels(tok, rotation=90, fontsize=3); ax[i, j].set_yticks(range(len(tok))); ax[i, j].set_yticklabels(tok, fontsize=3)
    plt.tight_layout(); plt.savefig(f"{fd}/attention_{n}.png", dpi=130); plt.close()
if len(R) > 1:  # final-number comparison table as an image-free text file
    with open(f"{fd}/summary.txt", "w") as f:
        for n, r in R.items(): x = r["result"]; f.write(f"{n}: steps {x['steps_done']} val_mlm_ppl {x['final_val_mlm_ppl']:.2f} val_mlm_acc {x['final_val_mlm_acc']:.4f} val_nsp_acc {x['final_val_nsp_acc']:.4f} (unigram ppl {x['unigram_val_ppl']:.0f} acc {x['unigram_val_acc']:.3f})\n")
print("figures written to", fd)
