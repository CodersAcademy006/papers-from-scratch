"""Figures + markdown tables from logs/{tag}_{task}_{model}_s{seed}.json (+ _sample.npz). make_all(tag)."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"ntm_lstm": "tab:blue", "ntm_ff": "tab:green", "lstm": "tab:red", "lstm256": "tab:orange"}
LAB = {"ntm_lstm": "NTM (LSTM controller)", "ntm_ff": "NTM (feedforward controller)", "lstm": "LSTM (param-matched)", "lstm256": "LSTM 256"}


def load(tag):
    runs = {}
    for f in sorted(glob.glob(f"logs/{tag}_*_s*.json")):
        d = json.load(open(f))
        if "hist" in d: runs.setdefault(d["task"], {}).setdefault(d["model"], []).append(d)
    return runs


def key_order(sz):  # sort test sizes numerically (tuples are strings like "(4, 4)")
    return sz if isinstance(sz, (int, float)) else 0


def sizes(gen):
    ks = list(gen)
    return ks, [eval(k) for k in ks]


def xval(s): return s if isinstance(s, int) else s[0] * s[1]


def curves(tag, task, R):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for m, rs in R.items():
        for k, (a, key, title) in enumerate(zip(ax, ["bit_err_ema", "evtrain_bit_err", "ev2x_bit_err"],
                                                 ["training bit errors / sequence (EMA)", "eval at largest training size", "eval at 2x the largest training size"])):
            for i, d in enumerate(rs):
                h = [r for r in d["hist"] if key in r]
                a.plot([r["iter"] for r in h], [r[key] for r in h], color=COL.get(m), alpha=0.8 if len(rs) == 1 else 0.5, label=LAB.get(m, m) if i == 0 else None)
            a.set_title(title); a.set_xlabel("iteration"); a.set_yscale("symlog", linthresh=1); a.grid(alpha=.3)
    ax[0].legend(); fig.suptitle(f"{task}: {tag}"); plt.tight_layout(); plt.savefig(f"figures/{tag}_{task}_curves.png", dpi=110); plt.close()


def generalisation(tag, task, R):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); rows = []
    for m, rs in R.items():
        ks, sz = sizes(rs[0]["gen"]); x = [xval(s) for s in sz]
        for a, key, yl in ((ax[0], "bit_err", "bit errors per sequence"), (ax[1], "seq_acc", "fraction of sequences with zero errors")):
            Y = np.array([[d["gen"][k][key] for k in ks] for d in rs])
            a.errorbar(x, Y.mean(0), Y.std(0) if len(rs) > 1 else None, marker="o", color=COL.get(m), label=LAB.get(m, m), capsize=3); a.set_ylabel(yl)
        rows.append((m, ks, np.array([[d["gen"][k]["bit_err"] for k in ks] for d in rs]), np.array([[d["gen"][k]["seq_acc"] for k in ks] for d in rs])))
    tm = next(iter(R.values()))[0]["train_max"]
    for a in ax: a.axvline(tm if task != "repeat" else tm * tm, color="k", ls="--", alpha=.5); a.set_xlabel("test size (copy: T, assoc: items, repeat: T*R)"); a.grid(alpha=.3)
    ax[0].set_yscale("symlog", linthresh=1); ax[0].legend(); fig.suptitle(f"{task}: length generalisation (dashed = largest training size)")
    plt.tight_layout(); plt.savefig(f"figures/{tag}_{task}_generalisation.png", dpi=110); plt.close()
    md = [f"### {task} ({tag}): bit errors per sequence (mean over seeds), sequence accuracy in brackets", "", "| model | " + " | ".join(rows[0][1]) + " |", "|---|" + "---|" * len(rows[0][1])]
    for m, ks, be, sa in rows: md.append(f"| {LAB.get(m, m)} | " + " | ".join(f"{be[:, i].mean():.1f} ({sa[:, i].mean():.2f})" for i in range(len(ks))) + " |")
    open(f"logs/{tag}_{task}_table.md", "w").write("\n".join(md) + "\n")


def samples(tag, task, R):
    ms = [m for m in R if m.startswith("ntm")] + [m for m in R if not m.startswith("ntm")][:1]
    if not ms: return
    for which in ("train", "long"):
        fig, ax = plt.subplots(len(ms), 5, figsize=(18, 3.4 * len(ms)), squeeze=False)
        for i, m in enumerate(ms):
            z = np.load(f"logs/{R[m][0]['name']}_sample.npz")
            mk = z[f"{which}_m"] > 0
            ax[i, 0].imshow(z[f"{which}_X"].T, aspect="auto", cmap="gray_r"); ax[i, 0].set_title(f"{LAB.get(m, m)}: input")
            ax[i, 1].imshow(z[f"{which}_Y"].T, aspect="auto", cmap="gray_r"); ax[i, 1].set_title("target")
            ax[i, 2].imshow(z[f"{which}_pred"].T, aspect="auto", cmap="gray_r", vmin=0, vmax=1); ax[i, 2].set_title("prediction (sigmoid)")
            if f"{which}_ww" in z:
                ax[i, 3].imshow(z[f"{which}_ww"].T, aspect="auto", cmap="viridis"); ax[i, 3].set_title("write weights (rows = location)")
                ax[i, 4].imshow(z[f"{which}_wr"].T, aspect="auto", cmap="viridis"); ax[i, 4].set_title("read weights")
            else:
                for a in ax[i, 3:]: a.axis("off")
            for a in ax[i]: a.set_xlabel("time step")
        fig.suptitle(f"{task} qualitative ({which} size)"); plt.tight_layout(); plt.savefig(f"figures/{tag}_{task}_samples_{which}.png", dpi=100); plt.close()


def heads(tag, task, R):
    ms = [m for m in R if m.startswith("ntm")]
    if not ms: return
    keys = [("w_gate_g", "interpolation gate g"), ("w_beta", "key strength beta"), ("w_gamma", "sharpening gamma"), ("w_entropy", "weight entropy"),
            ("w_shift_p1", "write shift +1 prob"), ("r_shift_p1", "read shift +1 prob"), ("w_shift_0", "write shift 0 prob"), ("mem_norm", "memory norm"), ("erase_mean", "mean erase gate")]
    fig, ax = plt.subplots(3, 3, figsize=(14, 9))
    for a, (k, t) in zip(ax.ravel(), keys):
        for m in ms:
            for d in R[m]: a.plot([r["iter"] for r in d["hist"]], [r[k] for r in d["hist"]], color=COL[m], alpha=.7, label=LAB[m])
        a.set_title(t); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=7); fig.suptitle(f"{task}: head statistics during training"); plt.tight_layout(); plt.savefig(f"figures/{tag}_{task}_heads.png", dpi=100); plt.close()


def make_all(tag):
    runs = load(tag)
    for task, R in runs.items():
        curves(tag, task, R); generalisation(tag, task, R); samples(tag, task, R); heads(tag, task, R)
    print("figures done:", {t: list(R) for t, R in runs.items()})


if __name__ == "__main__":
    import sys; make_all(sys.argv[1] if len(sys.argv) > 1 else "local")
