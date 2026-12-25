"""Figures + markdown table from logs/<tag>_<cfg>_s<seed>.json (all files with the tag, so runs split over processes combine).
python figures.py local"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ORDER = ["main_gat", "uniform", "gcn", "heads1", "heads1_f64", "citeseer_gat", "citeseer_uniform", "citeseer_gcn"]
NICE = {"main_gat": "GAT 8x8", "uniform": "uniform 1/deg 8x8", "gcn": "GCN-weights 8x8", "heads1": "GAT 1 head x 8", "heads1_f64": "GAT 1 head x 64",
        "citeseer_gat": "GAT 8x8", "citeseer_uniform": "uniform 1/deg 8x8", "citeseer_gcn": "GCN-weights 8x8"}
PAPER = {"main_gat": 83.0, "citeseer_gat": 72.5}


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
                             test_at_stop_mean=round(100 * float(np.mean([x["test_acc_at_stop"] for x in r])), 2)))
    return rows


def make(tag):
    logs = HERE / "logs"; figs = HERE / "figures"; figs.mkdir(exist_ok=True)
    files = sorted(p for p in logs.glob(f"{tag}_*_s[0-9]*.json"))
    docs = [json.load(open(p)) for p in files]
    results = [d["result"] for d in docs]
    json.dump(results, open(logs / f"{tag}_results.json", "w"), indent=1)
    rows = table(results)
    md = "| config | dataset | n | test % mean | std | min | max | val % | stop epoch | test % at stop (no restore) |\n|---|---|---|---|---|---|---|---|---|---|\n"
    ds_of = {r["cfg"]: r["dataset"] for r in results}
    md += "".join(f"| {NICE[r['cfg']]} | {ds_of[r['cfg']]} | {r['n']} | {r['test_mean']} | {r['test_std']} | {r['test_min']} | {r['test_max']} | {r['val_mean']} | {r['stop_epoch_mean']} | {r['test_at_stop_mean']} |\n" for r in rows)
    (logs / f"{tag}_summary.md").write_text(md); print(md)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a_, cfgs, title in ((ax[0], ["main_gat", "uniform", "gcn", "heads1", "heads1_f64"], "Cora"), (ax[1], ["citeseer_gat", "citeseer_uniform", "citeseer_gcn"], "Citeseer")):
        rr = [r for c in cfgs for r in rows if r["cfg"] == c]
        if not rr:
            continue
        a_.bar(range(len(rr)), [r["test_mean"] for r in rr], yerr=[r["test_std"] for r in rr], capsize=4, color="#4c78a8")
        a_.set_xticks(range(len(rr))); a_.set_xticklabels([NICE[r["cfg"]].replace(" ", "\n", 1) for r in rr], fontsize=8)
        pk = "main_gat" if title == "Cora" else "citeseer_gat"
        a_.axhline(PAPER[pk], color="r", ls=":", label=f"paper GAT {PAPER[pk]}"); a_.set_ylim(60 if title == "Cora" else 55, 90 if title == "Cora" else 80)
        a_.set_ylabel("test acc %"); a_.set_title(title); a_.legend(fontsize=8)
        for i, r in enumerate(rr):
            a_.text(i, r["test_mean"] + r["test_std"] + 0.3, f"{r['test_mean']:.1f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(figs / f"{tag}_ablations.png", dpi=120); plt.close()

    def hist(cfg, key):  # runs that stopped early are padded with their last value
        hs = [d["history"][key] for f, d in zip(files, docs) if d["result"]["cfg"] == cfg]
        n = max(len(h) for h in hs)
        return np.array([h + [h[-1]] * (n - len(h)) for h in hs])
    present = [c for c in ["main_gat", "uniform", "gcn", "heads1"] if any(r["cfg"] == c for r in results)]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a_, key, title in zip(ax.ravel(), ["train_loss", "val_loss", "train_acc", "val_acc", "test_acc", "attn1_norm_entropy"],
                              ["train loss (CE + L2)", "val loss", "train acc", "val acc", "test acc", "layer-1 attention entropy / log(deg) (1 = uniform)"]):
        for cfg in present:
            if key == "attn1_norm_entropy" and cfg in ("uniform", "gcn"):
                continue
            h = hist(cfg, key); m, s = np.nanmean(h, 0), np.nanstd(h, 0); x = np.arange(1, len(m) + 1)
            a_.plot(x, m, label=NICE[cfg]); a_.fill_between(x, m - s, m + s, alpha=0.15)
        a_.set_title(title, fontsize=9); a_.set_xlabel("epoch")
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(figs / f"{tag}_curves.png", dpi=120); plt.close()

    t = [r["test_acc"] * 100 for r in results if r["cfg"] == "main_gat"]
    if t:
        plt.figure(figsize=(5, 3.5)); plt.hist(t, bins=10); plt.axvline(83.0, color="r", ls=":"); plt.xlabel("test acc %"); plt.title(f"GAT on Cora, {len(t)} seeds")
        plt.tight_layout(); plt.savefig(figs / f"{tag}_seed_spread.png", dpi=120); plt.close()

    # attention histograms: GAT coefficients vs the uniform 1/deg baseline, summed over all seeds of the main config
    for cfg, name in (("main_gat", "cora"), ("citeseer_gat", "citeseer")):
        ds = [d for d in docs if d["result"]["cfg"] == cfg and d["attn"]]
        if not ds:
            continue
        fig, ax = plt.subplots(2, 3, figsize=(15, 7))
        for li in range(2):
            ah = np.sum([d["attn"][li]["alpha_hist"] for d in ds], 0); rh = np.sum([d["attn"][li]["rel_hist"] for d in ds], 0)
            ax[li, 0].bar(np.linspace(0, 1, 51)[:-1], ah, width=0.02, align="edge"); ax[li, 0].set_yscale("log")
            ax[li, 0].set_title(f"layer {li + 1}: attention coefficient alpha (all heads, {len(ds)} seeds)", fontsize=9); ax[li, 0].set_xlabel("alpha")
            ax[li, 1].bar(np.linspace(-3, 3, 51)[:-1], rh, width=0.12, align="edge"); ax[li, 1].axvline(0, color="r", ls=":")
            ax[li, 1].set_title(f"layer {li + 1}: log2(alpha x deg), 0 = exactly uniform (nodes with deg>1)", fontsize=9); ax[li, 1].set_xlabel("log2(alpha * deg)")
            ent = np.array([d["attn"][li]["norm_entropy_per_head"] for d in ds]).mean(0)
            ax[li, 2].bar(range(len(ent)), ent); ax[li, 2].axhline(1, color="r", ls=":"); ax[li, 2].set_ylim(0.8, 1.01)
            ax[li, 2].set_title(f"layer {li + 1}: mean entropy / log(deg) per head (1 = uniform)", fontsize=9); ax[li, 2].set_xlabel("head")
        plt.suptitle(f"GAT attention weights, {name}, restored best checkpoint"); plt.tight_layout(); plt.savefig(figs / f"{tag}_attention_{name}.png", dpi=120); plt.close()
    return results


if __name__ == "__main__":
    make(sys.argv[1])
