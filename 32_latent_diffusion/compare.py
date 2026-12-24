"""Pixel DDPM vs latent DDPM: figures and a markdown table from logs/diff_{tag}.json. usage: python compare.py PIXEL_TAG LATENT_TAG [AE_TAG] [OUT_SUFFIX]"""
import sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pt, lt = sys.argv[1], sys.argv[2]; aet = sys.argv[3] if len(sys.argv) > 3 else "main"; suf = sys.argv[4] if len(sys.argv) > 4 else ""
R = {k: json.load(open(f"logs/diff_{t}.json")) for k, t in [("pixel", pt), ("latent", lt)]}; ae = json.load(open(f"logs/ae_summary_{aet}.json")); ae_hist = json.load(open(f"logs/ae_{aet}.json"))
aes = ae_hist[-1]["elapsed_min"] * 60 if ae_hist else 0  # AE training wall time (seconds, includes data load)
C = {"pixel": "C0", "latent": "C1"}
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for k, r in R.items():
    e = r["evals"]; ax[0, 0].plot([x["step"] for x in e], [x["fd"] for x in e], "o-", color=C[k], label=k); ax[0, 1].plot([x["train_s"] / 60 for x in e], [x["fd"] for x in e], "o-", color=C[k], label=k)
    h = r["hist"]; ax[0, 2].plot([x["step"] for x in h], [x["loss"] for x in h], color=C[k], label=k)
    ax[1, 0].plot([x["step"] for x in e], [x["conf"] for x in e], "o-", color=C[k], label=k)
ref = R["pixel"]["ref_stats"]; ax[0, 0].set_xlabel("training step"); ax[0, 1].set_xlabel("training wall time (min, net steps only)"); [a.set_ylabel("Frechet distance (MNIST-classifier features, lower better)") for a in ax[0, :2]]
ax[0, 0].set_title("quality vs steps"); ax[0, 1].set_title("quality vs training time"); ax[0, 2].set_yscale("log"); ax[0, 2].set_title("L_simple (different data: not comparable in value)"); ax[0, 2].set_xlabel("step")
ax[1, 0].set_title(f"classifier confidence (real test: {ref['conf']:.2f})"); ax[1, 0].set_xlabel("step")
names = ["train step (s)", "sample / img (s)"]; sp = [R[k]["hist"][-1]["train_s"] / R[k]["hist"][-1]["step"] for k in R]; ss = [R[k]["evals"][-1]["sample_s_per_img"] for k in R]
x = np.arange(2); ax[1, 1].bar(x - 0.2, [sp[0], ss[0]], 0.4, color="C0", label="pixel"); ax[1, 1].bar(x + 0.2, [sp[1], ss[1]], 0.4, color="C1", label="latent"); ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(names); ax[1, 1].set_yscale("log"); ax[1, 1].set_title("measured wall time"); ax[1, 1].legend()
mm = [R[k]["fwd_macs_per_sample"] for k in R]; sm = [R[k]["evals"][-1]["sample_macs_per_img"] for k in R]
ax[1, 2].bar(x - 0.2, [3 * mm[0], sm[0]], 0.4, color="C0", label="pixel"); ax[1, 2].bar(x + 0.2, [3 * mm[1], sm[1]], 0.4, color="C1", label="latent"); ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels(["train MACs / sample-step", "sampling MACs / image"]); ax[1, 2].set_yscale("log"); ax[1, 2].set_title("counted MACs (conv+linear)"); ax[1, 2].legend()
for a in ax.ravel(): a.grid(alpha=0.3)
ax[0, 0].legend(); plt.tight_layout(); plt.savefig(f"figures/compare_pixel_vs_latent{suf}.png", dpi=130); plt.close()
# sample grids side by side
import matplotlib.image as mi
fig, ax = plt.subplots(1, 2, figsize=(9, 5))
for a, k, t in zip(ax, ["pixel", "latent"], [pt, lt]): a.imshow(mi.imread(f"figures/samples_{t}.png"), cmap="gray"); a.set_title(f"{k}-space DDPM samples (EMA)"); a.axis("off")
plt.tight_layout(); plt.savefig(f"figures/samples_side_by_side{suf}.png", dpi=130); plt.close()
f = lambda k, key: R[k]["evals"][-1][key]
rows = [("unet params", *[f"{R[k]['params']:,}" for k in R]), ("data shape per sample", "1x32x32 = 1024", "4x8x8 = 256"),
        ("training steps", *[R[k]["hist"][-1]["step"] for k in R]), ("train wall s / step (bs64, this machine)", *[f"{R[k]['hist'][-1]['train_s'] / R[k]['hist'][-1]['step']:.3f}" for k in R]),
        ("unet fwd MACs / sample", *[f"{R[k]['fwd_macs_per_sample']:.2e}" for k in R]), ("sampling MACs / image (T steps + decoder)", *[f"{f(k, 'sample_macs_per_img'):.2e}" for k in R]),
        ("sampling wall s / image", *[f"{f(k, 'sample_s_per_img'):.3f}" for k in R]), ("final Frechet distance (n=%d)" % f("pixel", "n"), *[f"{f(k, 'fd'):.2f}" for k in R]),
        ("classifier confidence", *[f"{f(k, 'conf'):.3f}" for k in R]), ("class entropy (max 2.303)", *[f"{f(k, 'class_entropy'):.3f}" for k in R])]
t = "| metric | pixel DDPM | latent DDPM |\n|---|---|---|\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
t += f"\n\nAutoencoder: test reconstruction mse {ae['test_rec_mse_full']:.4f} (data in [-1,1]), latent {ae['latent_shape']}, {ae['params']:,} params, scale factor {ae['scale']:.3f}, AE training {aes / 60:.1f} min wall.\nReal-test reference confidence {ref['conf']:.3f}, class entropy {ref['class_entropy']:.3f}.\n"
open(f"logs/results_table{suf}.md", "w").write(t); print(t)
