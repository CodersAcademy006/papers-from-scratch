"""Figures from logs/*.json and logs/params_base.npz: training curves, ablation comparison, attention-head heatmaps."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import transformer as T
runs = {n: json.load(open(f"logs/{n}.json")) for n in ("base", "heads1", "nope")}
lab = dict(base="4 heads + PE (base)", heads1="1 head + PE", nope="4 heads, no PE")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for n, r in runs.items():
    h = r["hist"]; ax[0].plot([x["epoch"] for x in h], [x["train_nll"] for x in h], label=lab[n])
    ev = [x for x in h if "val_bleu" in x]; ax[1].plot([x["epoch"] for x in ev], [x["val_nll"] for x in ev], label=lab[n]); ax[2].plot([x["epoch"] for x in ev], [x["val_bleu"] for x in ev], label=lab[n])
for a_, t in zip(ax, ("train NLL / token", "val NLL / token", "val BLEU (500 pairs, greedy)")): a_.set_title(t); a_.set_xlabel("epoch"); a_.legend(); a_.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/training_curves.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.5)); names = list(runs); v = [runs[n]["result"]["test_bleu_bestval"] for n in names]
ax.bar([lab[n] for n in names] + ["15_gru (paper 15)"], v + [10.35], color=["C0", "C1", "C2", "gray"]); ax.set_ylabel("test BLEU (2000 pairs)")
for i, y in enumerate(v + [10.35]): ax.text(i, y + .1, f"{y:.2f}", ha="center")
plt.xticks(rotation=15, fontsize=8); plt.tight_layout(); plt.savefig("figures/ablation_bleu.png", dpi=130); plt.close()
# heatmaps: teacher-forced on one test pair, last encoder self-attn and last decoder cross-attn, all heads
cfg = json.load(open("logs/base.json"))["result"]["cfg"]; P = dict(np.load("logs/params_base.npz")); voc = json.load(open("../15_gru/data/vocab.json"))
si = {w: i for i, w in enumerate(voc["src"])}; ti = {w: i for i, w in enumerate(voc["tgt"])}
rows = [l.rstrip("\n").split("\t") for l in open("../15_gru/data/test.tsv", encoding="utf8")]
for k in (0, 3):
    d, e = rows[k][0].split(), rows[k][1].split(); src = np.array([[si.get(w, 3) for w in d]]); tout = np.array([[ti.get(w, 3) for w in e] + [2]]); tin = np.concatenate([[[1]], tout[:, :-1]], 1)
    sm = np.ones(src.shape, np.float32); enc, ec = T.encode(P, cfg, src, sm, None); _, dc = T.decode(P, cfg, tin, enc, sm, None)
    for title, a_, xl, yl, fn in (("encoder self-attention, last layer", ec[1][-1][0][5][0], d, d, "enc_self"), ("decoder cross-attention, last layer", dc[1][-1][3][5][0], d, e + ["</s>"], "cross"), ("decoder self-attention, last layer", dc[1][-1][0][5][0], e + ["</s>"], e + ["</s>"], "dec_self")):
        H = a_.shape[0]; fig, ax = plt.subplots(1, H, figsize=(4 * H, 4))
        for hh in range(H):
            ax[hh].imshow(a_[hh], cmap="viridis", vmin=0, vmax=1); ax[hh].set_title(f"head {hh + 1}"); ax[hh].set_xticks(range(len(xl))); ax[hh].set_xticklabels(xl, rotation=90, fontsize=7)
            ax[hh].set_yticks(range(len(yl))); ax[hh].set_yticklabels(yl, fontsize=7)
        fig.suptitle(f"{title} (test pair {k}, teacher forced)"); plt.tight_layout(); plt.savefig(f"figures/heatmap_{fn}_{k}.png", dpi=120); plt.close()
print("figures written")
