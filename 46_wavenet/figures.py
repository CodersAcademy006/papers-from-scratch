"""Figures + audio from the finished runs in logs/*.json|npz. Usage: python figures.py [--prefix P] [--gen_seconds 2]
Makes: figures/curves.png (train + held-out bits), figures/arms_bits.png (arm comparison vs count baselines), figures/fast_vs_slow.png,
figures/spectrograms.png, samples/*.wav, logs/results.json, logs/results_table.md."""
import argparse, glob, json, os, time, wave
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wavenet as wn
from data import get_data, SR

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default=""); ap.add_argument("--gen_seconds", type=float, default=2.0)
ap.add_argument("--clips", type=int, default=2000); ap.add_argument("--slow_n", type=int, default=300)
a = ap.parse_args()
LOG, FIG, SMP = [os.path.join(HERE, d) for d in ("logs", "figures", "samples")]
for d in (FIG, SMP): os.makedirs(d, exist_ok=True)
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(LOG, "*-s[0-9]*.json"))) if os.path.basename(f).startswith(a.prefix) and (a.prefix or not os.path.basename(f).startswith("smoke-"))]
runs = [r for r in runs if "arm" in r]
arms = [x for x in ("dilated2", "dilated1", "undilated") if any(r["arm"] == x for r in runs)]
col = {"dilated2": "C0", "dilated1": "C1", "undilated": "C3"}
tr, ho, clips, names, info = get_data(a.clips)

# ---- count baselines on held-out samples (bits per sample)
cnt1 = np.bincount(tr, minlength=256) + 0.5; p1 = cnt1 / cnt1.sum()
uni_bits = float(-np.log2(p1[ho]).mean())
c2 = np.full((256, 256), 0.1); np.add.at(c2, (tr[:-1], tr[1:]), 1); p2 = c2 / c2.sum(1, keepdims=True)
bi_bits = float(-np.log2(p2[ho[:-1], ho[1:]]).mean())
print("baselines  uniform 8.000  unigram %.3f  order-1 %.3f" % (uni_bits, bi_bits))

# ---- curves
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for r in runs:
    c = col[r["arm"]]
    ax[0].plot(r["curves"]["step"], r["curves"]["train_bits"], c, alpha=0.25, lw=0.8)
    ax[1].plot([e["step"] for e in r["evals"]], [e["eval_bits_late"] for e in r["evals"]], c + "o-", label=f"{r['arm']} s{r['seed']} (RF {r['RF']})")
for ax_, t in zip(ax, ["train bits/sample (raw minibatches)", "held-out bits/sample, positions t>=1023"]):
    ax_.set_xlabel("step"); ax_.set_title(t); ax_.axhline(bi_bits, c="gray", ls="--", lw=0.8); ax_.axhline(uni_bits, c="gray", ls=":", lw=0.8)
ax[1].legend(fontsize=7); ax[0].set_ylabel("bits"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "curves.png"), dpi=130); plt.close()

# ---- arms bar chart + table
table = []
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for i, arm in enumerate(arms):
    rs = [r for r in runs if r["arm"] == arm]
    v = [r["final"]["eval_bits_late"] for r in rs]; va = [r["final"]["eval_bits_all"] for r in rs]; ac = [r["final"]["eval_acc"] for r in rs]
    ax.bar(i, np.mean(v), color=col[arm], yerr=[[np.mean(v) - min(v)], [max(v) - np.mean(v)]] if len(v) > 1 else None, capsize=4)
    ax.text(i, np.mean(v) + 0.02, f"{np.mean(v):.3f}", ha="center", fontsize=8)
    table.append(dict(arm=arm, RF=rs[0]["RF"], RF_ms=rs[0]["RF"] / SR * 1000, layers=rs[0]["layers"], params=rs[0]["params"], seeds=len(rs),
                      steps=int(np.mean([r["steps_done"] for r in rs])), bits_late_mean=float(np.mean(v)), bits_late_min=float(min(v)), bits_late_max=float(max(v)),
                      bits_all_mean=float(np.mean(va)), acc_mean=float(np.mean(ac)), wall_s_mean=float(np.mean([r["wall_s"] for r in rs]))))
ax.axhline(bi_bits, c="gray", ls="--", label=f"order-1 count model {bi_bits:.2f}"); ax.axhline(uni_bits, c="gray", ls=":", label=f"unigram {uni_bits:.2f}"); ax.axhline(8, c="k", lw=0.5, label="uniform 8.00")
ax.set_xticks(range(len(arms))); ax.set_xticklabels([f"{t['arm']}\nRF {t['RF']}" for t in table]); ax.set_ylabel("held-out bits per sample (t>=1023)"); ax.legend(fontsize=7)
ax.set_ylim(min(t["bits_late_min"] for t in table) - 0.5, 8.2); plt.tight_layout(); plt.savefig(os.path.join(FIG, "arms_bits.png"), dpi=130); plt.close()

# ---- fast vs slow generation on the trained dilated2 (float64), then audio
def load(tag):
    z = np.load(os.path.join(LOG, tag + ".npz")); dil = [int(d) for d in z["dil"]]
    return {k: z[k].astype(np.float64) for k in z.files if k != "dil"}, dil
best = {}
for arm in arms:
    rs = sorted([r for r in runs if r["arm"] == arm], key=lambda r: r["final"]["eval_bits_late"]); best[arm] = rs[0]["tag"]
res = {"baselines": {"uniform_bits": 8.0, "unigram_bits": uni_bits, "order1_bits": bi_bits}, "table": table, "data": info, "best_tag": best}
P, dil = load(best[arms[0]])
us = np.random.default_rng(7).random(a.slow_n)
t = time.time(); xf, lf = wn.generate_fast(P, dil, a.slow_n, us); tf = time.time() - t
t = time.time(); xs_, ls = wn.generate_slow(P, dil, a.slow_n, us); ts = time.time() - t
res["fast_vs_slow"] = {"arm": arms[0], "n": a.slow_n, "fast_s": tf, "slow_s": ts, "speedup": ts / tf, "max_abs_logit_diff": float(np.abs(lf - ls).max()), "samples_equal": bool((xf == xs_).all()),
                       "fast_ms_per_sample": tf / a.slow_n * 1e3}
# slow cost grows with history, measure slow time per step at several history lengths for the figure
Ls = [64, 128, 256, 512, 1024, 2048]; slow_ms = []
for L in Ls:
    h = np.random.default_rng(1).integers(0, 256, (1, L)); t = time.time(); wn.forward(P, h, dil); slow_ms.append((time.time() - t) * 1e3)
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(Ls, slow_ms, "o-", label="slow: full forward on history, per new sample"); ax.axhline(tf / a.slow_n * 1e3, c="C2", label="fast: queue step, per new sample")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("history length (samples)"); ax.set_ylabel("ms per generated sample (float64, 1 thread)"); ax.legend(fontsize=8)
ax.set_title(f"fast generation: identical samples, max logit diff {res['fast_vs_slow']['max_abs_logit_diff']:.1e}"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "fast_vs_slow.png"), dpi=130); plt.close()
print("fast vs slow", res["fast_vs_slow"])

def wavsave(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())

n = int(a.gen_seconds * SR); sig = {}
real = wn.mulaw_decode(ho[:n]); sig["real held-out"] = real; wavsave(os.path.join(SMP, "real_heldout.wav"), real)
for arm in arms:
    P, dil = load(best[arm]); us = np.random.default_rng(11).random(n)
    t = time.time(); x, _ = wn.generate_fast(P, dil, n, us); print(arm, "generated", n, "samples in %.1fs" % (time.time() - t), flush=True)
    sig[f"{arm} (RF {wn.receptive_field(dil)})"] = wn.mulaw_decode(x[1:]); wavsave(os.path.join(SMP, f"gen_{arm}.wav"), sig[f"{arm} (RF {wn.receptive_field(dil)})"])
fig, axs = plt.subplots(1, len(sig), figsize=(3.6 * len(sig), 3.6), sharey=True)
for ax, (k, v) in zip(np.atleast_1d(axs), sig.items()):
    ax.specgram(v, NFFT=256, Fs=SR, noverlap=192, cmap="magma", vmin=-120, vmax=-30); ax.set_title(k, fontsize=9); ax.set_xlabel("s")
np.atleast_1d(axs)[0].set_ylabel("Hz"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "spectrograms.png"), dpi=130); plt.close()

json.dump(res, open(os.path.join(LOG, "results.json"), "w"), indent=1)
with open(os.path.join(LOG, "results_table.md"), "w") as f:
    f.write("| arm | RF (samples / ms) | layers | params | seeds | steps | held-out bits (t>=1023) mean [min,max] | bits all positions | next-sample acc |\n|---|---|---|---|---|---|---|---|---|\n")
    for t_ in table: f.write(f"| {t_['arm']} | {t_['RF']} / {t_['RF_ms']:.0f} | {t_['layers']} | {t_['params']} | {t_['seeds']} | {t_['steps']} | {t_['bits_late_mean']:.3f} [{t_['bits_late_min']:.3f}, {t_['bits_late_max']:.3f}] | {t_['bits_all_mean']:.3f} | {t_['acc_mean']:.3f} |\n")
    f.write(f"\nbaselines on the same held-out samples: uniform 8.000, unigram {uni_bits:.3f}, order-1 count model {bi_bits:.3f} bits/sample.\n")
print(open(os.path.join(LOG, "results_table.md")).read())
