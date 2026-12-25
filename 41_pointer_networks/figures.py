"""Figures + summary table from logs/<tag>_*.json.  usage: python figures.py [tag]   (MPLBACKEND=Agg)"""
import glob, json, sys, warnings
warnings.filterwarnings("ignore", message="Mean of empty slice")
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ptrnet, tasks

tag = sys.argv[1] if len(sys.argv) > 1 else "local"
R = [json.load(open(f)) for f in sorted(glob.glob(f"logs/{tag}_*_s[0-9].json"))]
runs = defaultdict(list)
for r in R: runs[(r["args"]["task"], r["args"]["mode"])].append(r)
TASKS = [t for t in ("hull", "sort", "tsp") if any(k[0] == t for k in runs)]; MODES = ["ptr", "att", "plain"]
COL = {"ptr": "C3", "att": "C0", "plain": "C2"}; LAB = {"ptr": "Ptr-Net (paper)", "att": "LSTM+attention, fixed vocab", "plain": "LSTM seq2seq, fixed vocab"}
def smooth(x, k=8): x = np.array(x); return np.convolve(x, np.ones(k) / k, "valid") if len(x) > k else x

# 1. training curves
fig, ax = plt.subplots(2, len(TASKS), figsize=(4.6 * len(TASKS), 7), squeeze=False)
for j, t in enumerate(TASKS):
    for m in MODES:
        for i, r in enumerate(runs.get((t, m), [])):
            st = [c["step"] for c in r["curve"]]; kw = dict(color=COL[m], alpha=0.8, label=LAB[m] if i == 0 else None)
            ax[0, j].plot(st[len(st) - len(smooth([c["loss"] for c in r["curve"]])):], smooth([c["loss"] for c in r["curve"]]), **kw)
            ax[1, j].plot([e["step"] for e in r["evals"]], [np.mean([e["res"][str(n)]["exact"] for n in r["cfg"]["eval"] if n <= r["cfg"]["nmax"]]) for e in r["evals"]], "o-", **kw)
    ax[0, j].set_title(f"{t}: train loss (teacher forced)"); ax[0, j].set_yscale("log"); ax[1, j].set_title(f"{t}: exact match, in-distribution n"); ax[1, j].set_xlabel("step"); ax[1, j].set_ylim(-0.02, 1.02)
ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"figures/{tag}_training_curves.png", dpi=120); plt.close()

# 2. length generalisation (the paper's main point: the pointer head has no fixed output vocabulary)
for metric, ylab in (("exact", "exact-match sequence accuracy"), ("tok", "token accuracy")):
    fig, ax = plt.subplots(1, len(TASKS), figsize=(4.8 * len(TASKS), 3.8), squeeze=False)
    for j, t in enumerate(TASKS):
        for m in MODES:
            rs = runs.get((t, m), [])
            if not rs: continue
            ns = rs[0]["cfg"]["eval"]; Y = np.array([[r["final"][str(n)][metric] for n in ns] for r in rs])
            ax[0, j].errorbar(ns, Y.mean(0), Y.std(0) if len(rs) > 1 else None, fmt="o-", color=COL[m], label=LAB[m], capsize=2)
        c0 = runs[(t, "ptr")][0]["cfg"]; ax[0, j].axvspan(c0["nmin"], c0["nmax"], color="gray", alpha=0.15, label="train n range"); ax[0, j].set_title(t); ax[0, j].set_xlabel("n (inputs at test time)"); ax[0, j].set_ylim(-0.02, 1.02)
    ax[0, 0].set_ylabel(ylab); ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"figures/{tag}_length_generalisation_{metric}.png", dpi=120); plt.close()

# 3. table
L = ["| task | head | seeds | steps | " + " | ".join(f"exact n={n}" for n in [0]) + " |"]
rows = []
for t in TASKS:
    ns = runs[(t, "ptr")][0]["cfg"]["eval"]; nmax = runs[(t, "ptr")][0]["cfg"]["nmax"]
    rows += [f"\n**{t}** (train n {runs[(t, 'ptr')][0]['cfg']['nmin']}-{nmax}, fixed-vocab heads have V = {nmax + 1}; exact-match %, token acc % in brackets; `*` = longer than training)\n",
             "| head | seeds | " + " | ".join(f"n={n}{'*' if n > nmax else ''}" for n in ns) + (" | TSP length ratio (valid tours) |" if t == "tsp" else " |"), "|---|---|" + "---|" * len(ns) + ("---|" if t == "tsp" else "")]
    for m in MODES:
        rs = runs.get((t, m), [])
        if not rs: continue
        cell = lambda n: f"{100 * np.mean([r['final'][str(n)]['exact'] for r in rs]):.1f} ({100 * np.mean([r['final'][str(n)]['tok'] for r in rs]):.1f})"
        extra = ""
        if t == "tsp": extra = " | " + " / ".join(f"{np.nanmean([r['final'][str(n)]['ratio'] for r in rs]):.3f}" for n in ns) + " |"
        rows.append(f"| {LAB[m]} | {len(rs)} | " + " | ".join(cell(n) for n in ns) + (extra if t == "tsp" else " |"))
open(f"logs/{tag}_summary.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))

# 4. qualitative: pointer-net hull and tsp, in-distribution and longer than training (needs saved params)
def qual(task, ns, fn):
    import os
    f = f"logs/{tag}_{task}_ptr_s0-params.npz"
    if not os.path.exists(f): return
    p = {k: v for k, v in np.load(f).items()}; fig, ax = plt.subplots(2, len(ns), figsize=(4 * len(ns), 8)); rng = np.random.default_rng(77)
    for j, n in enumerate(ns):
        X, tg, tm, pts = tasks.make_batch(task, n, 1, rng); pred = ptrnet.greedy(p, "ptr", X, n + 1)[0]; seq = [int(x) for x in pred if x]
        a0 = ax[0, j]; a0.scatter(*pts[0].T, c="k", s=14); gt = [int(x) for x in tg[0] if x]
        for s_, c_, ls in ((gt, "g", "-"), (seq, "r", "--")):
            q = pts[0][[i - 1 for i in s_ if 1 <= i <= n]]; q = np.vstack([q, q[:1]]) if len(q) else q
            if len(q): a0.plot(q[:, 0], q[:, 1], c_ + ls, lw=1.5)
        a0.set_title(f"{task} n={n}: truth green, prediction red dashed\n{'EXACT' if seq == gt else 'differs'}", fontsize=8); a0.set_aspect("equal")
        # attention heatmap: re-run teacher-forced steps with the model's own greedy choices to show the pointer distribution per step
        Em, Hs, h, c, _ = ptrnet.encode(p, X.astype(np.float32)); Uah = Hs @ p["Ua"]; ones = np.ones((1, n + 1), np.float32); prev = np.zeros(1, int); M = []
        for _t in range(len(seq) + 1):
            h, c, pr, _k = ptrnet.dec_step(p, "ptr", Em[np.arange(1), prev], h, c, Hs, Uah, ones); M.append(pr[0]); prev = np.array([pr[0].argmax()])
        ax[1, j].imshow(np.array(M), aspect="auto", cmap="viridis"); ax[1, j].set_xlabel("input position (0 = END)"); ax[1, j].set_ylabel("output step"); ax[1, j].set_title("pointer distribution p(next | ...)", fontsize=8)
    plt.tight_layout(); plt.savefig(fn, dpi=110); plt.close()
qual("hull", [10, 15, 30, 50], f"figures/{tag}_qualitative_hull.png"); qual("tsp", [6, 8, 10], f"figures/{tag}_qualitative_tsp.png"); qual("sort", [8, 12, 24], f"figures/{tag}_qualitative_sort.png")
