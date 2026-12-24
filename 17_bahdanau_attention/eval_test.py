"""Test BLEU (2000 pairs, greedy), BLEU by source length vs the 15 baseline, alignment heatmaps, training-curve figures.
usage: python eval_test.py [path to 15_gru/logs/params.npz]  (baseline params are gitignored; pass the main-checkout copy)"""
import sys, json, importlib.util, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from train import load, batch, translate, bleu, vocab, att_stats
base_npz = sys.argv[1] if len(sys.argv) > 1 else "../15_gru/logs/params.npz"
p = dict(np.load("logs/cont/params.npz")); test = load("test"); refs = [e for _, e in test]
hyps, atts = translate(p, test, True); b = bleu(refs, hyps); ent, pk = att_stats(atts)
# baseline (paper 15) through its own code
spec = importlib.util.spec_from_file_location("gru_nmt", "../15_gru/gru_nmt.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
bp = dict(np.load(base_npz)); bh = []
for i in range(0, len(test), 128):
    src, sm, *_ = batch(test[i:i + 128]); out = g.greedy(bp, src, sm, 2)
    for row in out:
        w = []
        for j in row:
            if j in (0, 2): break
            w.append(vocab["tgt"][j])
        bh.append(w)
bb = bleu(refs, bh)
bins = [(3, 4), (5, 6), (7, 8), (9, 10)]; rows = []
for lo, hi in bins:
    ix = [i for i, (d, _) in enumerate(test) if lo <= len(d) <= hi]
    rows.append(dict(bin=f"{lo}-{hi}", n=len(ix), attn=bleu([refs[i] for i in ix], [hyps[i] for i in ix]), baseline=bleu([refs[i] for i in ix], [bh[i] for i in ix])))
res = dict(test_bleu=b, baseline_test_bleu=bb, n=len(test), att_entropy=ent, att_peak=pk, by_src_len=rows,
           mean_hyp_len=float(np.mean([len(h) for h in hyps])), mean_ref_len=float(np.mean([len(r) for r in refs])))
json.dump(res, open("logs/test_bleu.json", "w"), indent=1); print(json.dumps(res, indent=1))
ex = [dict(src=" ".join(d), ref=" ".join(e), attn=" ".join(h), baseline=" ".join(x)) for (d, e), h, x in zip(test[:30], hyps[:30], bh[:30])]
json.dump(ex, open("logs/test_examples.json", "w"), indent=1, ensure_ascii=False)
# curves
tr = json.load(open("logs/train.json"))["hist"] + json.load(open("logs/cont/train.json"))["hist"];bt = json.load(open("../15_gru/logs/train.json"))["hist"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot([r["epoch"] for r in tr], [r["train_loss"] for r in tr], label="RNNsearch train"); ax[0].plot([r["epoch"] for r in tr], [r["val_loss"] for r in tr], label="RNNsearch val")
ax[0].plot([r["epoch"] for r in bt], [r["train_loss"] for r in bt], "--", label="GRU baseline train"); ax[0].set_title("loss per token"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot([r["epoch"] for r in tr], [r["val_bleu"] for r in tr], label="RNNsearch"); ax[1].plot([r["epoch"] for r in bt], [r["val_bleu"] for r in bt], "--", label="GRU baseline")
ax[1].set_title("val BLEU (500 pairs, greedy)"); ax[1].set_xlabel("epoch"); ax[1].legend()
ax[2].plot([r["epoch"] for r in tr], [r["att_entropy"] for r in tr], label="entropy (nats)"); ax[2].plot([r["epoch"] for r in tr], [r["att_peak"] for r in tr], label="mean peak weight")
ax[2].set_title("attention sharpness on val"); ax[2].set_xlabel("epoch"); ax[2].legend(); plt.tight_layout(); plt.savefig("figures/training_curves.png", dpi=120); plt.close()
fig, a = plt.subplots(figsize=(6, 4)); x = np.arange(len(rows)); a.bar(x - .2, [r["baseline"] for r in rows], .4, label=f"GRU baseline ({bb:.2f})"); a.bar(x + .2, [r["attn"] for r in rows], .4, label=f"RNNsearch ({b:.2f})")
a.set_xticks(x); a.set_xticklabels([f'{r["bin"]}\nn={r["n"]}' for r in rows]); a.set_xlabel("source length (words)"); a.set_ylabel("test BLEU"); a.legend(); plt.tight_layout(); plt.savefig("figures/bleu_by_length.png", dpi=120); plt.close()
# heatmaps: first 8 test sentences with a non-empty hypothesis
pick = [i for i in range(len(test)) if len(hyps[i]) >= 4][:8]; fig, axs = plt.subplots(2, 4, figsize=(18, 8))
for a, i in zip(axs.ravel(), pick):
    al = atts[i][:len(hyps[i]) + 1]; sw = test[i][0]; tw = hyps[i] + ["</s>"]
    a.imshow(al, cmap="gray_r", vmin=0, vmax=1); a.set_xticks(range(len(sw))); a.set_xticklabels(sw, rotation=70, fontsize=8); a.set_yticks(range(len(tw))); a.set_yticklabels(tw, fontsize=8)
    a.set_xlabel("source (de)"); a.set_ylabel("hypothesis (en)")
plt.tight_layout(); plt.savefig("figures/alignments.png", dpi=120); plt.close()
