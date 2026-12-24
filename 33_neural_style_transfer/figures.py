"""Figures from logs/<tag>_*.json.  python figures.py <tag>   (tag = full | smoke | local)"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "full"
L = {}
for p in glob.glob(os.path.join(HERE, "logs", tag + "_*.json")):
    n = os.path.basename(p)[len(tag) + 1:-5]
    if n.startswith("driver"):
        continue
    L[n] = json.load(open(p))
FIG = os.path.join(HERE, "figures")


def img(n):
    return np.asarray(Image.open(os.path.join(FIG, "out_%s_%s.png" % (tag, n))))


def triple(n, ax, title=None):  # file is content | result | style, show the result only
    a = img(n); w = a.shape[1] // 3
    ax.imshow(a[:, w:2 * w]); ax.axis("off"); ax.set_title(title or n, fontsize=8)


def have(*ns):
    return all(n in L for n in ns)


def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "%s_%s.png" % (tag, name)), dpi=130); plt.close()


# 1 main results: content | result | style for both styles
for n in [k for k in ("main_starry", "main_wave") if k in L]:
    a = img(n); plt.figure(figsize=(9, 3.2)); plt.imshow(a); plt.axis("off")
    plt.title("%s: content | result | style (L-BFGS, avg pool, alpha/beta=1e-3)" % n, fontsize=9); save("result_" + n)

# 2 training curves of the main run
if have("main_starry"):
    R = L["main_starry"]["rows"]; ev = [r["eval"] for r in R]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for k in ("loss", "loss_content", "loss_style"):
        ax[0].semilogy(ev, [r[k] for r in R], label=k)
    ax[0].set_xlabel("function evaluations"); ax[0].legend(); ax[0].set_title("loss (weighted)")
    for l in ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]:
        ax[1].semilogy(ev, [r["style_" + l] for r in R], label=l)
    ax[1].legend(); ax[1].set_xlabel("function evaluations"); ax[1].set_title("per-layer weighted style loss")
    ax[2].semilogy(ev, [r["grad_norm"] for r in R]); ax[2].set_xlabel("function evaluations"); ax[2].set_title("gradient norm")
    save("curves_main")

# 3 alpha/beta sweep (paper Fig. 3 analogue)
bs = [(n, L[n]["config"]["beta"]) for n in L if n.startswith("beta_") or n == "main_starry"]
if len(bs) >= 2:
    bs.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(1, len(bs), figsize=(3 * len(bs), 3.4))
    for a, (n, b) in zip(np.atleast_1d(ax), bs):
        s = L[n]["summary"]
        triple(n, a, "alpha/beta=%g\ncontent %.2e  style %.2e" % (1 / b, s["raw_content"], s["raw_style"]))
    save("alpha_beta_sweep")
    plt.figure(figsize=(4.5, 3.8))
    plt.loglog([L[n]["summary"]["raw_content"] for n, _ in bs], [L[n]["summary"]["raw_style"] for n, _ in bs], "o-")
    for n, b in bs:
        plt.annotate("%g" % (1 / b), (L[n]["summary"]["raw_content"], L[n]["summary"]["raw_style"]), fontsize=8)
    plt.xlabel("raw content loss"); plt.ylabel("raw style loss"); plt.title("content/style trade-off (label = alpha/beta)")
    save("tradeoff")

# 4 style layer depth (paper Fig. 1 style reconstructions) and content layer
sl = [n for n in ("style_to_conv1_1", "style_to_conv2_1", "style_to_conv3_1", "style_to_conv4_1", "main_starry") if n in L]
if len(sl) >= 2:
    fig, ax = plt.subplots(1, len(sl), figsize=(3 * len(sl), 3.2))
    for a, n in zip(np.atleast_1d(ax), sl):
        triple(n, a, "style layers up to " + (n.split("_to_")[1] if "_to_" in n else "conv5_1"))
    save("style_layer_depth")
if have("main_starry", "content_conv2_2"):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.4))
    triple("main_starry", ax[0], "content layer conv4_2"); triple("content_conv2_2", ax[1], "content layer conv2_2")
    save("content_layer")

# 5 optimiser and pooling comparison, init comparison
cmp_ = [n for n in ("main_starry", "adam_lr2", "adam_lr10", "maxpool", "init_content") if n in L]
if len(cmp_) >= 2:
    fig, ax = plt.subplots(1, len(cmp_) + 1, figsize=(3 * (len(cmp_) + 1), 3.2))
    for a, n in zip(ax, cmp_):
        triple(n, a, "%s\nfinal loss %.3g" % (n, L[n]["summary"]["final_loss"]))
    for n in cmp_:
        R = L[n]["rows"]; ax[-1].semilogy([r["eval"] for r in R], [r["loss"] for r in R], label=n)
    ax[-1].legend(fontsize=7); ax[-1].set_xlabel("function evaluations"); ax[-1].set_title("total loss")
    save("optimiser_pool_init")

# table
with open(os.path.join(HERE, "logs", "%s_results_table.md" % tag), "w") as f:
    f.write("| run | beta | optimiser | pool | evals | final loss | raw content | raw style | wall s |\n|---|---|---|---|---|---|---|---|---|\n")
    for n in sorted(L):
        c, s = L[n]["config"], L[n]["summary"]
        f.write("| %s | %g | %s | %s | %d | %.4g | %.4g | %.4g | %.0f |\n" % (n, c["beta"], c["method"], c["pool"], s["evals_done"], s["final_loss"], s["raw_content"], s["raw_style"], s["wall_s"]))
print(open(os.path.join(HERE, "logs", "%s_results_table.md" % tag)).read())
