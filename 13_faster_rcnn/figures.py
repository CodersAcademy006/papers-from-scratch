"""Figures from logs/<tag>.json (+ checkpoints for samples). usage: python figures.py PREFIX TAG [TAG ...]   (PREFIX names the output files)
Tags are expected to be one alt run and optionally one joint run; any tags work, each gets its own curve and bar."""
import json, sys, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", message=".*in matmul")
from voc_data import CLASSES

pre, tags = sys.argv[1], sys.argv[2:]
logs = {t: json.load(open(f"logs/{t}.json")) for t in tags}
COL = ["#2a6f97", "#b3402a", "#2a7f62", "#8a5a9e"]


def smooth(v, k=15):
    v = np.asarray(v, float)
    return np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")[:len(v)]


# 1) training curves: one panel per loss part, x = global iteration
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
for ci, (t, d) in enumerate(logs.items()):
    r = d["rows"]; x = np.arange(len(r))
    for a_, key, title in ((ax[0, 0], "rpn_cls", "RPN classification loss"), (ax[0, 1], "rpn_reg", "RPN box regression loss (Eq.1 reg term, lambda included)"),
                           (ax[0, 2], "rpn_acc", "RPN objectness accuracy on sampled anchors"), (ax[1, 0], "head_cls", "Fast R-CNN classification loss"),
                           (ax[1, 1], "head_reg", "Fast R-CNN box regression loss"), (ax[1, 2], "grad_norm", "gradient norm before clipping")):
        pts = [(i, row[key]) for i, row in zip(x, r) if key in row]
        if pts:
            xs, ys = zip(*pts); a_.plot(xs, smooth(ys), color=COL[ci], label=t, lw=1.4); a_.set_title(title, fontsize=9)
    if d["config"]["mode"] == "alt":  # stage boundaries
        st = [row["stage"] for row in r]
        for i in range(1, len(st)):
            if st[i] != st[i - 1]:
                for a_ in ax.flat:
                    a_.axvline(i, color=COL[ci], ls=":", lw=0.8)
for a_ in ax.flat:
    a_.set_xlabel("training step (all stages concatenated)"); a_.legend(fontsize=7)
plt.suptitle("13 Faster R-CNN training curves (smoothed, window 15; dotted = alternating-training stage boundaries)")
plt.tight_layout(); plt.savefig(f"figures/{pre}_curves.png", dpi=130); plt.close()

# 2) proposal recall vs number of proposals, with random-anchor baseline
fig, ax = plt.subplots(figsize=(7, 5)); ci = 0
base = None
for t, d in logs.items():
    for e in d["evals"]:
        if e["name"] in ("final_unified", "stage1_rpn_proposals"):
            Ns = sorted(int(k) for k in e["recall"]); ax.plot(Ns, [e["recall"][str(N)] for N in Ns], "o-", color=COL[ci % 4], label=f"{t}: {e['name']}"); ci += 1
            base = e
if base:
    Ns = sorted(int(k) for k in base["recall_random_anchors"]); ax.plot(Ns, [base["recall_random_anchors"][str(N)] for N in Ns], "k--", label="random anchors (no learning)")
ax.set_xlabel("proposals per image"); ax.set_ylabel("recall at IOU 0.5 (non-difficult GT)"); ax.set_title("RPN proposal recall"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"figures/{pre}_recall.png", dpi=130); plt.close()

# 3) mAP bars + timing
names, maps, ts = [], [], []
for t, d in logs.items():
    for e in d["evals"]:
        if e["name"] != "stage1_rpn_proposals":
            names.append(f"{t}\n{e['name'].replace('_', ' ')}"); maps.append(e["mAP"]); ts.append((e["t_rpn_per_img"] * 1000, e["t_head_per_img"] * 1000))
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].bar(range(len(maps)), maps, color=COL[:len(maps)] if len(maps) <= 4 else "#2a6f97"); ax[0].set_xticks(range(len(maps))); ax[0].set_xticklabels(names, fontsize=6)
for i, m in enumerate(maps):
    ax[0].text(i, m, "%.3f" % m, ha="center", va="bottom", fontsize=8)
ax[0].set_ylabel("mAP@0.5 (VOC07 11-point)"); ax[0].set_title("detection mAP on %d val images" % list(logs.values())[0]["evals"][-1]["n"])
ax[1].bar(range(len(ts)), [a for a, b in ts], label="trunk + RPN + proposals", color="#2a6f97"); ax[1].bar(range(len(ts)), [b for a, b in ts], bottom=[a for a, b in ts], label="RoI pool + head", color="#b3402a")
ax[1].set_xticks(range(len(ts))); ax[1].set_xticklabels(names, fontsize=6); ax[1].set_ylabel("ms per image (numpy, CPU, 1 thread)"); ax[1].legend(fontsize=8)
ax[1].set_title("test-time cost split (paper: proposals cost 10 ms of 198 ms)")
plt.tight_layout(); plt.savefig(f"figures/{pre}_map_timing.png", dpi=130); plt.close()

# 4) per-class AP for each final eval
fig, ax = plt.subplots(figsize=(12, 4.5)); w = 0.8 / len(logs)
for ci, (t, d) in enumerate(logs.items()):
    aps = np.nan_to_num(np.array(d["evals"][-1]["aps"], float)); ax.bar(np.arange(20) + ci * w, aps, w, color=COL[ci], label=t)
ax.set_xticks(np.arange(20) + 0.4 - w / 2); ax.set_xticklabels(CLASSES, rotation=60, fontsize=8); ax.set_ylabel("AP@0.5"); ax.legend(); ax.set_title("per-class AP")
plt.tight_layout(); plt.savefig(f"figures/{pre}_per_class.png", dpi=130); plt.close()

# 5) qualitative: first 8 val images, GT green, detections red (score > 0.3, top 5), proposals blue thin
try:
    from frcnn import Net, propose_batch, detect_one, SIZE
    from voc_data import build
    im, bx = build("val", SIZE); t = tags[-1]; kind = "final"
    net = Net(0); z = np.load(f"checkpoints/{t}_{kind}.npz"); P = net.params()
    for k in P:
        P[k][...] = z[k]
    x = im[:8].transpose(0, 3, 1, 2).astype(np.float64) / 255 - 0.5
    f = net.features(x); props = propose_batch(net, f)
    rois = np.vstack([np.c_[np.full(len(q), j), q] for j, q in enumerate(props)]); cl, rg = net.head_forward(f, rois)
    fig, ax = plt.subplots(2, 4, figsize=(14, 7.5)); off = 0
    for j, a_ in enumerate(ax.flat):
        q = props[j]; dets = detect_one(cl[off:off + len(q)], rg[off:off + len(q)], q); off += len(q)
        a_.imshow(im[j]); a_.axis("off")
        for b in q[:10]:
            a_.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#4a90d9", lw=0.5, alpha=0.7))
        for g in bx[j]:
            g = g * SIZE if False else g; a_.add_patch(plt.Rectangle((g[0] * SIZE, g[1] * SIZE), (g[2] - g[0]) * SIZE, (g[3] - g[1]) * SIZE, fill=False, ec="#2a9d4a", lw=1.8))
        for d_ in sorted(dets, key=lambda v: -v[4])[:5]:
            if d_[4] > 0.3:
                a_.add_patch(plt.Rectangle((d_[0], d_[1]), d_[2] - d_[0], d_[3] - d_[1], fill=False, ec="#d62828", lw=1.5))
                a_.text(d_[0], d_[1], f"{CLASSES[d_[5]]} {d_[4]:.2f}", color="white", fontsize=6, bbox=dict(fc="#d62828", pad=0.5, lw=0))
    plt.suptitle(f"{t}: val images, GT green, detections red (score>0.3), top-10 proposals blue")
    plt.tight_layout(); plt.savefig(f"figures/{pre}_samples.png", dpi=130); plt.close()
except Exception as ex:
    print("samples skipped:", repr(ex))
print("figures written for", pre)
