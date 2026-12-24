"""Figures + Griffin-Lim audio previews from a finished run. usage: python figures.py [TAG ...]   (TAG '' = main run, e.g. _noloc for the ablation; first TAG is the main one)
writes figures/*.png and logs/audio/*.wav"""
import sys, json, math, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tacotron2 as T, audio
sys.argv = [sys.argv[0]] + [x for x in sys.argv[1:] if x.startswith("--")]  # keep train.py's argparse happy; tags read below
TAGS = [x for x in os.environ.get("TAGS", "").split(",")] if os.environ.get("TAGS") else [""]
from train import load, make_batch, align_stats, R, M
os.makedirs("figures", exist_ok=True); os.makedirs("logs/audio", exist_ok=True)
runs = {t: json.load(open(f"logs/train{t}.json")) for t in TAGS if os.path.exists(f"logs/train{t}.json")}
name = lambda t: {"": "location-sensitive (paper)", "_noloc": "no location features"}.get(t, t or "main")
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for t, r in runs.items():
    h = r["hist"]; s = [x["step"] for x in h]
    for i, (k, ttl) in enumerate((("val_L_pre", "val MSE decoder mel"), ("val_L_post", "val MSE after post-net"), ("val_L_stop", "val stop BCE"),
                                  ("align_corr", "teacher-forced alignment: corr(centroid, step)"), ("align_diag", "alignment mass within diagonal band"), ("free_stop_ratio", "free-running steps / true steps (1 = right)"))):
        a_ = ax.flat[i]; a_.plot(s, [x[k] for x in h], label=name(t)); a_.set_title(ttl, fontsize=9); a_.set_xlabel("step")
ax.flat[5].axhline(1, c="k", ls=":"); ax.flat[4].legend(fontsize=8); plt.tight_layout(); plt.savefig("figures/training_curves.png", dpi=110); plt.close()
t0 = TAGS[0]; r = runs[t0]; d = np.load(f"logs/params{t0}.npz"); p = {k: d[k] for k in d.files if k not in ("mu", "sd")}; mu, sd = d["mu"], float(d["sd"])
snaps = np.load(f"logs/align_snaps{t0}.npz"); st = snaps["steps"]; pick = np.unique(np.linspace(0, len(st) - 1, 8).astype(int))
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for a_, i in zip(ax.flat, pick): a_.imshow(snaps[f"a{st[i]}"].T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1); a_.set_title(f"step {st[i]}", fontsize=9); a_.set_xlabel("decoder step"); a_.set_ylabel("character")
plt.suptitle("Attention alignment of one fixed validation utterance (teacher forced) over training"); plt.tight_layout(); plt.savefig("figures/alignment_evolution.png", dpi=110); plt.close()
nv = len(r["val_text"]); data, texts = load(r["args"]["data"]); order = np.random.default_rng(r["args"]["seed"]).permutation(len(data)); val = [data[i] for i in order[:nv]]; vt = [str(texts[i]) for i in order[:nv]]
n = 6; vb = make_batch(val[:n], mu, sd); L, _, aux = T.loss_grads(p, *vb[:2], vb[2], vb[3], vb[4], R, want_grads=False)
pre, post, fal, stop_at = T.synth(p, vb[0], vb[1], R, M, max_steps=2 * vb[4].shape[1]); ndv = [math.ceil(len(m) / R) for _, m in val[:n]]
fig, ax = plt.subplots(2, n, figsize=(3.3 * n, 7))
for i in range(n):
    nc = len(val[i][0]); nd = ndv[i]; fd = int(stop_at[i]) + 1 if stop_at[i] >= 0 else fal.shape[1]
    ax[0, i].imshow(aux["alpha"][i, :nd, :nc].T, origin="lower", aspect="auto", vmin=0, vmax=1); ax[0, i].set_title(f"TF: {vt[i][:28]}", fontsize=7)
    ax[1, i].imshow(fal[i, :fd, :nc].T, origin="lower", aspect="auto", vmin=0, vmax=1); ax[1, i].set_title(f"free-run, stop at {fd}/{nd}", fontsize=7); ax[1, i].set_xlabel("decoder step")
ax[0, 0].set_ylabel("char (teacher forced)"); ax[1, 0].set_ylabel("char (free running)"); plt.tight_layout(); plt.savefig("figures/alignment_final.png", dpi=110); plt.close()
fig, ax = plt.subplots(3, 3, figsize=(13, 8))
for c, i in enumerate((0, 1, 2)):
    nf = len(val[i][1]); fd = min(post.shape[1], (int(stop_at[i]) + 1) * R if stop_at[i] >= 0 else post.shape[1]); tru = val[i][1]
    syn = post[i, :fd] * sd + mu
    for rw, (m, ttl) in enumerate(((tru, "real log-mel"), (syn, "free-running prediction (post-net)"), ((vb[2][i, :nf] * sd + mu) * 0 + (aux["post"][i, :nf] * sd + mu), "teacher-forced prediction"))):
        ax[rw, c].imshow(m.T, origin="lower", aspect="auto", vmin=-11.5, vmax=2); ax[rw, c].set_title(f"{ttl}: {vt[i][:24]}", fontsize=7)
    audio.save_wav(f"logs/audio/val{i}_real_griffinlim.wav", audio.griffin_lim(tru)); audio.save_wav(f"logs/audio/val{i}_predicted_griffinlim.wav", audio.griffin_lim(syn))
plt.tight_layout(); plt.savefig("figures/mel_samples.png", dpi=110); plt.close()
print("figures written", [x for x in sorted(os.listdir("figures"))])
