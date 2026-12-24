"""Figures from logs/*.json. usage: python plot.py [logs_dir] [figures_dir] [name ...]  (default names: main postLN noScaleInit)"""
import sys, json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ld = sys.argv[1] if len(sys.argv) > 1 else "logs"; fd = sys.argv[2] if len(sys.argv) > 2 else "figures"; names = sys.argv[3:] or ["main", "postLN", "noScaleInit"]; os.makedirs(fd, exist_ok=True)
R = {n: json.load(open(f"{ld}/{n}.json")) for n in names if os.path.exists(f"{ld}/{n}.json")}; r0 = next(iter(R.values()))["result"]; bl = r0["baselines"]
sm = lambda y, w=10: np.convolve(y, np.ones(w) / w, mode="valid") if len(y) > w else np.asarray(y)
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for i, (n, r) in enumerate(R.items()):
    t = r["train_hist"]; s = [x["step"] for x in t]; h = r["hist"]; hs = [x["step"] for x in h]; c0 = f"C{i}"
    if t:
        ys = sm([x["loss"] for x in t]); ax[0, 0].plot(s[len(s) - len(ys):], ys, color=c0, alpha=.5, label=f"{n} train")
        for a_, k in ((ax[1, 0], "grad_norm"), (ax[1, 1], "resid_rms_out"), (ax[1, 2], "grad_norm_block0")): a_.plot(s, [x[k] for x in t], color=c0, label=n)
    ax[0, 0].plot(hs, [x["val_loss"] for x in h], "o--", color=c0, label=f"{n} val"); ax[0, 1].plot(hs, [x["val_bpb"] for x in h], "o-", color=c0, label=n)
    if r.get("ctx_sweep"): ax[0, 2].plot([x["ctx"] for x in r["ctx_sweep"]], [x["val_ppl"] for x in r["ctx_sweep"]], "o-", color=c0, label=n)
ax[0, 0].axhline(bl["bigram_val_nll"], color="gray", ls=":", label="bigram"); ax[0, 0].axhline(bl["unigram_val_nll"], color="gray", ls="--", label="unigram"); ax[0, 1].axhline(bl["bigram_val_bpb"], color="gray", ls=":", label="bigram"); ax[0, 1].axhline(bl["unigram_val_bpb"], color="gray", ls="--", label="unigram")
ax[0, 2].axhline(bl["bigram_val_ppl"], color="gray", ls=":", label="bigram"); ax[0, 2].axhline(bl["unigram_val_ppl"], color="gray", ls="--", label="unigram"); ax[0, 2].set_xscale("log", base=2); ax[0, 2].set_yscale("log")
for a_, t_ in zip(ax.flat, ["loss (train smoothed, val), nats/token", "val bits per byte", "val ppl vs context length (non-overlapping windows)", "grad norm (pre-clip)", "residual stream RMS after last block", "grad norm of block 0"]): a_.set_title(t_, fontsize=9); a_.legend(fontsize=7)
for a_ in ax[1]: a_.set_xlabel("step")
ax[0, 0].set_ylim(top=min(7, ax[0, 0].get_ylim()[1])); plt.tight_layout(); plt.savefig(f"{fd}/training_curves.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, (n, r) in enumerate(R.items()):
    if r.get("pos_curve"): ax[0].plot(range(1, len(r["pos_curve"]) + 1), r["pos_curve"], color=f"C{i}", label=n)
    if r.get("ctx_sweep"): ax[1].plot([x["ctx"] for x in r["ctx_sweep"]], [x["val_bpb"] for x in r["ctx_sweep"]], "o-", color=f"C{i}", label=n)
ax[0].axhline(bl["bigram_val_nll"], color="gray", ls=":", label="bigram"); ax[0].set_xscale("log", base=2); ax[0].set_xlabel("position in window (tokens of context + 1)"); ax[0].set_title("val loss per position, full-length windows", fontsize=9)
ax[1].axhline(bl["bigram_val_bpb"], color="gray", ls=":", label="bigram"); ax[1].set_xscale("log", base=2); ax[1].set_xlabel("window length"); ax[1].set_title("val bits per byte vs window length", fontsize=9)
for a_ in ax: a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{fd}/context_length.png", dpi=110); plt.close()
with open(f"{fd}/summary.txt", "w") as f:
    f.write(f"baselines (same tokens, val): uniform ppl {bl['uniform_val_ppl']:.0f}, unigram ppl {bl['unigram_val_ppl']:.1f} bpb {bl['unigram_val_bpb']:.3f}, bigram ppl {bl['bigram_val_ppl']:.1f} bpb {bl['bigram_val_bpb']:.3f}\n")
    for n, r in R.items():
        x = r["result"]; fv = x.get("final_full_val")
        f.write(f"{n}: ln={x['ln']} scale_init={x['scale_init']} steps {x['steps_done']}/{x['steps_planned']} diverged_at {x.get('diverged_at')} " + (f"full val ppl {fv['val_ppl']:.2f} bpb {fv['val_bpb']:.3f}\n" if fv else "no final eval\n"))
print("figures written to", fd)
