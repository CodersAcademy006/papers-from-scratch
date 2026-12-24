"""Figures + markdown table from logs/<tag>_*.json. python figures.py local"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ORDER = ["main_d2_renorm", "depth1", "depth3", "depth4", "norm_ipa", "norm_sym", "norm_raw", "mlp"]
NICE = {"main_d2_renorm": "GCN 2-layer renorm", "depth1": "1 layer", "depth3": "3 layers", "depth4": "4 layers",
        "norm_ipa": "I + D^-1/2 A D^-1/2 (no renorm)", "norm_sym": "D^-1/2 A D^-1/2 (no self loop)", "norm_raw": "A (no norm)", "mlp": "MLP (A = I)"}


def table(results):
    rows = []
    for c in ORDER:
        r = [x for x in results if x["cfg"] == c]
        if r:
            t = np.array([x["test_acc"] for x in r]) * 100
            rows.append(dict(cfg=c, n=len(r), test_mean=round(float(t.mean()), 2), test_std=round(float(t.std()), 2),
                             test_min=round(float(t.min()), 2), test_max=round(float(t.max()), 2),
                             val_mean=round(100 * float(np.mean([x["val_acc"] for x in r])), 2),
                             stop_epoch_mean=round(float(np.mean([x["stop_epoch"] for x in r])), 1),
                             test_at_best_val_mean=round(100 * float(np.mean([x["test_at_best_val_acc"] for x in r])), 2)))
    return rows


def make(tag):
    logs = HERE / "logs"; figs = HERE / "figures"; figs.mkdir(exist_ok=True)
    results = json.load(open(logs / f"{tag}_results.json"))
    rows = table(results)
    md = "| config | n | test % mean | std | min | max | val % | stop epoch | test % at best val |\n|---|---|---|---|---|---|---|---|---|\n"
    md += "".join(f"| {NICE[r['cfg']]} | {r['n']} | {r['test_mean']} | {r['test_std']} | {r['test_min']} | {r['test_max']} | {r['val_mean']} | {r['stop_epoch_mean']} | {r['test_at_best_val_mean']} |\n" for r in rows)
    (logs / f"{tag}_summary.md").write_text(md); print(md)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a_, cfgs, title in ((ax[0], ["depth1", "main_d2_renorm", "depth3", "depth4"], "depth (renorm, 16 hidden)"),
                            (ax[1], ["main_d2_renorm", "norm_ipa", "norm_sym", "norm_raw", "mlp"], "propagation matrix (2 layers)")):
        rr = sorted([r for r in rows if r["cfg"] in cfgs], key=lambda r: cfgs.index(r["cfg"]))
        a_.bar(range(len(rr)), [r["test_mean"] for r in rr], yerr=[r["test_std"] for r in rr], capsize=4, color="#4c78a8")
        a_.set_xticks(range(len(rr))); a_.set_xticklabels([NICE[r["cfg"]].replace(" (", "\n(") for r in rr], fontsize=7)
        a_.axhline(81.5, color="r", ls=":", label="paper 81.5"); a_.set_ylim(0, 90); a_.set_ylabel("test acc %"); a_.set_title(title); a_.legend()
        for i, r in enumerate(rr):
            a_.text(i, r["test_mean"] + r["test_std"] + 1, f"{r['test_mean']:.1f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(figs / f"{tag}_ablations.png", dpi=120); plt.close()

    def hist(cfg, key):  # runs that stopped early are padded with their last value
        hs = [json.load(open(p))["history"][key] for p in sorted(logs.glob(f"{tag}_{cfg}_s*.json"))]
        n = max(len(h) for h in hs)
        return np.array([h + [h[-1]] * (n - len(h)) for h in hs])
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a_, key, title in zip(ax.ravel(), ["train_loss", "val_loss", "train_acc", "val_acc", "test_acc", "grad_norm_w0"],
                              ["train loss (CE + L2)", "val loss", "train acc", "val acc", "test acc", "grad norm W0"]):
        for cfg in ["main_d2_renorm", "depth1", "depth3", "depth4", "mlp"]:
            if not list(logs.glob(f"{tag}_{cfg}_s*.json")):
                continue
            h = hist(cfg, key); m, s = h.mean(0), h.std(0); x = np.arange(1, len(m) + 1)
            a_.plot(x, m, label=NICE[cfg]); a_.fill_between(x, m - s, m + s, alpha=0.15)
        a_.set_title(title); a_.set_xlabel("epoch")
        if key == "grad_norm_w0":
            a_.set_yscale("log")
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(figs / f"{tag}_curves.png", dpi=120); plt.close()
    t = [r["test_acc"] * 100 for r in results if r["cfg"] == "main_d2_renorm"]
    plt.figure(figsize=(5, 3.5)); plt.hist(t, bins=10); plt.axvline(81.5, color="r", ls=":"); plt.xlabel("test acc %"); plt.title(f"main config, {len(t)} seeds")
    plt.tight_layout(); plt.savefig(figs / f"{tag}_seed_spread.png", dpi=120); plt.close()


if __name__ == "__main__":
    make(sys.argv[1])
