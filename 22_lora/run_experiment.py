"""LoRA experiment: pretrain MLP on MNIST, adapt to 90-degree-rotated MNIST with full finetune / last layer / LoRA r in {1,2,4,8}.
usage: python run_experiment.py --mode smoke|full [--deadline MIN]
Writes logs/*.json, logs/results.md, figures/*.png. Saves partial results if the deadline hits."""
import argparse, json, os, time
import numpy as np
from lora import MLP, ce, set_mode, Adam, grad_norm, accuracy
from mnist_data import load_mnist, rot90

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
ap.add_argument("--deadline", type=float, default=120.0, help="minutes for the whole run")
args = ap.parse_args()
T0 = time.time()
def left(): return args.deadline * 60 - (time.time() - T0)

CFG = {
    "smoke": dict(pre_n=5000, pre_ep=1, N=200, N_sweep=[100, 200], ep=2, lrs=[3e-3], seeds=1, abl_seeds=1, sw_seeds=1, val=500, test=1000),
    "full": dict(pre_n=45000, pre_ep=8, N=2000, N_sweep=[200, 500, 2000, 8000], ep=40, lrs=[3e-4, 1e-3, 3e-3, 1e-2, 3e-2], seeds=5, abl_seeds=3, sw_seeds=3, val=2000, test=10000),
}[args.mode]
ALPHA = 16.0  # constant alpha, so s = alpha/r (paper Sec 4.1: "set alpha to the first r we try")
MAIN = {"full": dict(mode="full"), "last": dict(mode="last"),
        **{f"lora_r{r}": dict(mode="lora", r=r, alpha=ALPHA) for r in (1, 2, 4, 8)}}
ABL = {"lora_r4_alpha4": dict(mode="lora", r=4, alpha=4.0), "lora_r4_alpha64": dict(mode="lora", r=4, alpha=64.0),
       "lora_r4_Binit0.1": dict(mode="lora", r=4, alpha=ALPHA, b_std=0.1)}
SW_ARMS = ["full", "last", "lora_r1", "lora_r4", "lora_r8"]
OUT = "logs"; FIG = "figures"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

GROUP = "22_lora" if args.mode == "full" else "22_lora_smoke"
# ---- wandb (offline ok, no-op stub if import/init fails) ----
class _Stub:
    def log(self, *a, **k): pass
    def finish(self): pass
    summary = {}
try:
    import wandb
    def new_run(name, cfg):
        try: return wandb.init(project="papers-from-scratch", group=GROUP, name=("smoke-" if args.mode == "smoke" else "") + name, config=cfg, reinit=True, settings=wandb.Settings(init_timeout=120))
        except Exception as e:
            print("wandb init failed, stub:", e); return _Stub()
except Exception as e:
    print("no wandb:", e); wandb = None
    def new_run(name, cfg): return _Stub()

# ---- data ----
Xtr, ytr, Xte, yte = load_mnist()
pre_X, pre_y = Xtr[:CFG["pre_n"]], ytr[:CFG["pre_n"]]
pool_X, pool_y = rot90(Xtr[45000:53000]), ytr[45000:53000]           # adaptation pool (rotated), disjoint from pretraining
val_X, val_y = rot90(Xtr[58000:58000 + CFG["val"]]), ytr[58000:58000 + CFG["val"]]
te_X, te_y = rot90(Xte[:CFG["test"]]), yte[:CFG["test"]]              # shifted-task test
orig_X, orig_y = Xte[:CFG["test"]], yte[:CFG["test"]]                  # original-task test (forgetting)
print("data: pretrain", pre_X.shape, "pool", pool_X.shape, "val", val_X.shape, "test", te_X.shape, flush=True)

def batches(n, bs, rng):
    p = rng.permutation(n)
    for i in range(0, n, bs): yield p[i:i + bs]

# ---- pretrain ----
t = time.time(); rng = np.random.default_rng(0)
base = MLP([784, 256, 256, 10], rng)
for L in base.layers: L.train = {"W", "b"}
opt = Adam(base, 1e-3); run = new_run("pretrain", dict(CFG, stage="pretrain")); pre_hist = []
for ep in range(CFG["pre_ep"]):
    tl = []; te0 = time.time()
    for idx in batches(len(pre_X), 128, rng):
        loss, d = ce(base.forward(pre_X[idx]), pre_y[idx]); opt.step(base.backward(d)); tl.append(loss)
    h = dict(epoch=ep + 1, pre_train_loss=float(np.mean(tl)), pre_test_acc_orig=accuracy(base, orig_X, orig_y), pre_test_acc_rot=accuracy(base, te_X, te_y), pre_epoch_time=time.time() - te0)
    pre_hist.append(h); run.log(h); print("pretrain", h, flush=True)
run.finish()
for L in base.layers: L.train = set()
zero_shot = accuracy(base, te_X, te_y); print("pretrained: orig acc %.4f, rotated zero-shot %.4f (%.0fs)" % (accuracy(base, orig_X, orig_y), zero_shot, time.time() - t), flush=True)
W0 = [L.W.copy() for L in base.layers]

def delta_stats(m):
    """Frobenius norm, 90%-energy rank and singular values of the weight update, per layer."""
    fro, r90, sv = [], [], []
    for L, w0 in zip(m.layers, W0):
        dW = L.delta() if L.r else L.W - w0
        s = np.linalg.svd(dW, compute_uv=False); e = np.cumsum(s ** 2)
        fro.append(float(np.sqrt(e[-1]))); r90.append(int(np.searchsorted(e, 0.9 * e[-1]) + 1) if e[-1] > 0 else 0); sv.append(s)
    return fro, r90, sv

def infer_ms(m, X, reps=15):
    m.forward(X[:200]); t = time.time()
    for _ in range(reps): m.forward(X)
    return (time.time() - t) / reps * 1000

def adapt(cfg, lr, seed, N, wb=None, final_checks=False):
    rng = np.random.default_rng(1000 + seed)
    m = set_mode(base, cfg["mode"], rng, r=cfg.get("r", 4), alpha=cfg.get("alpha", ALPHA), b_std=cfg.get("b_std", 0.0))
    perm = rng.permutation(len(pool_X))[:N] if N < len(pool_X) else rng.permutation(len(pool_X))
    X, y = pool_X[perm], pool_y[perm]; opt = Adam(m, lr); hist = []
    init = dict(init_val_acc=accuracy(m, val_X, val_y), init_test_acc_orig=accuracy(m, orig_X, orig_y))
    if wb: wb.log(dict(epoch=0, **init))
    for ep in range(CFG["ep"]):
        t0 = time.time(); tl, ta, gn = [], [], []
        for idx in batches(N, 64, rng):
            lg = m.forward(X[idx]); loss, d = ce(lg, y[idx]); gs = m.backward(d); gn.append(grad_norm(gs)); opt.step(gs)
            tl.append(loss); ta.append((lg.argmax(1) == y[idx]).mean())
        dt = time.time() - t0; fro, r90, sv = delta_stats(m)
        h = dict(epoch=ep + 1, train_loss=float(np.mean(tl)), train_acc=float(np.mean(ta)), val_acc=accuracy(m, val_X, val_y),
                 test_acc=accuracy(m, te_X, te_y), test_acc_orig=accuracy(m, orig_X, orig_y), grad_norm=float(np.mean(gn)), lr=lr,
                 trainable_params=m.n_trainable(), trainable_frac=m.n_trainable() / base.n_total(), epoch_time=dt, samples_per_s=N / dt,
                 delta_fro_total=float(np.sqrt(sum(f * f for f in fro))), delta_rank90_mean=float(np.mean(r90)))
        for k in range(len(fro)): h[f"delta_fro_L{k}"] = fro[k]; h[f"delta_rank90_L{k}"] = r90[k]
        if cfg["mode"] == "lora":
            h["A_norm"] = float(np.sqrt(sum((L.A ** 2).sum() for L in m.layers))); h["B_norm"] = float(np.sqrt(sum((L.B ** 2).sum() for L in m.layers)))
        hist.append(h)
        if wb: wb.log(h)
    res = dict(final=hist[-1], hist=hist, init=init, sv_L1=[float(v) for v in sv[1]], trainable=m.n_trainable())
    if final_checks and cfg["mode"] == "lora":
        mm = m.merged(); lg1 = m.forward(te_X); lg2 = mm.forward(te_X)
        res["merge"] = dict(max_abs_logit_diff=float(np.abs(lg1 - lg2).max()), preds_equal=bool((lg1.argmax(1) == lg2.argmax(1)).all()),
                            acc_unmerged=accuracy(m, te_X, te_y), acc_merged=accuracy(mm, te_X, te_y),
                            infer_ms_unmerged=infer_ms(m, te_X), infer_ms_merged=infer_ms(mm, te_X),
                            merged_params=mm.n_total(), base_params=base.n_total())
        if wb: wb.log({"merge_max_abs_logit_diff": res["merge"]["max_abs_logit_diff"], "infer_ms_unmerged": res["merge"]["infer_ms_unmerged"], "infer_ms_merged": res["merge"]["infer_ms_merged"]})
    return res

def agg(runs, key): v = [r["final"][key] for r in runs]; return float(np.mean(v)), float(np.std(v))

R = dict(config=CFG, mode=args.mode, zero_shot_rot=zero_shot, orig_acc=accuracy(base, orig_X, orig_y), pretrain=pre_hist, lr_sweep={}, best_lr={}, main={}, ablation={}, nsweep={}, partial=False)
def save():
    json.dump(R, open(f"{OUT}/results_{args.mode}.json", "w"))

# ---- lr sweep (seed 0, picked on val set, never on test) ----
for arm, cfg in MAIN.items():
    sw = {}
    for lr in CFG["lrs"]:
        if left() < 60: R["partial"] = True; break
        sw[lr] = adapt(cfg, lr, 0, CFG["N"])["final"]["val_acc"]; print("lr sweep", arm, lr, "val", round(sw[lr], 4), flush=True)
    R["lr_sweep"][arm] = {str(k): v for k, v in sw.items()}
    R["best_lr"][arm] = max(sw, key=sw.get) if sw else CFG["lrs"][len(CFG["lrs"]) // 2]
save()

# ---- main runs (wandb per arm-seed) ----
def do_group(store, arms, seeds, N, wandb_on, tag, checks):
    for arm, cfg in arms.items():
        lr = R["best_lr"].get(arm, R["best_lr"]["lora_r4"]); runs = []
        for s in range(seeds):
            if left() < 60: R["partial"] = True; break
            wb = new_run(f"{tag}{arm}-s{s}", dict(arm=arm, seed=s, N=N, lr=lr, **cfg)) if wandb_on else None
            r = adapt(cfg, lr, s, N, wb, final_checks=checks); runs.append(r)
            if wb:
                wb.log({"final_test_acc": r["final"]["test_acc"], "zero_shot_rot_acc": zero_shot})
                if wandb is not None and "sv_L1" in r:
                    try: wb.log({"delta_sv_L1_hist": wandb.Histogram(np.array(r["sv_L1"]))})
                    except Exception: pass
                wb.finish()
            print(tag, arm, "seed", s, "test %.4f orig %.4f params %d" % (r["final"]["test_acc"], r["final"]["test_acc_orig"], r["trainable"]), flush=True)
        if runs: store[arm] = dict(lr=lr, N=N, runs=runs)
        save()

do_group(R["main"], MAIN, CFG["seeds"], CFG["N"], True, "", True)
do_group(R["ablation"], ABL, CFG["abl_seeds"], CFG["N"], True, "abl-", True)
for N in CFG["N_sweep"]:
    R["nsweep"][str(N)] = {}
    do_group(R["nsweep"][str(N)], {a: MAIN[a] for a in SW_ARMS}, CFG["sw_seeds"], N, False, f"N{N}-", False)

# ---- report + figures ----
def table():
    L = ["| arm | trainable params | % of full | shifted test acc (mean +- std) | orig-task acc after adapt | merge max logit diff | infer ms unmerged / merged |", "|---|---|---|---|---|---|---|"]
    full_p = R["main"].get("full", {}).get("runs", [{"trainable": 1}])[0]["trainable"]
    for arm, g in R["main"].items():
        a, s = agg(g["runs"], "test_acc"); o, _ = agg(g["runs"], "test_acc_orig"); p = g["runs"][0]["trainable"]
        mg = [r["merge"] for r in g["runs"] if "merge" in r]
        md = "%.1e" % max(x["max_abs_logit_diff"] for x in mg) if mg else "-"; ms = "%.2f / %.2f" % (np.mean([x["infer_ms_unmerged"] for x in mg]), np.mean([x["infer_ms_merged"] for x in mg])) if mg else "-"
        L.append(f"| {arm} (lr {g['lr']}) | {p} | {100 * p / full_p:.1f} | {a:.4f} +- {s:.4f} | {o:.4f} | {md} | {ms} |")
    L += ["", f"pretrained zero-shot on rotated test: {zero_shot:.4f}; pretrained on original test: {R['orig_acc']:.4f}", "", "Ablation (r=4):", "", "| arm | init val acc (epoch 0) | init orig-task acc | final shifted test acc |", "|---|---|---|---|"]
    for arm, g in list(R["main"].items())[4:5] + list(R["ablation"].items()):
        L.append(f"| {arm} | {np.mean([r['init']['init_val_acc'] for r in g['runs']]):.4f} | {np.mean([r['init']['init_test_acc_orig'] for r in g['runs']]):.4f} | {agg(g['runs'], 'test_acc')[0]:.4f} |")
    L += ["", "Adaptation-set size sweep (shifted test acc):", "", "| N | " + " | ".join(SW_ARMS) + " |", "|---|" + "---|" * len(SW_ARMS)]
    for N, d in R["nsweep"].items(): L.append(f"| {N} | " + " | ".join(("%.4f" % agg(d[a]["runs"], "test_acc")[0]) if a in d else "-" for a in SW_ARMS) + " |")
    L += ["", "lr sweep (val acc, seed 0):", ""] + [f"- {a}: {v}" for a, v in R["lr_sweep"].items()]
    return "\n".join(L)
open(f"{OUT}/results_{args.mode}.md", "w").write(table()); print(table())

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ms = R["main"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, g in ms.items():
        a, s = agg(g["runs"], "test_acc"); ax.errorbar(g["runs"][0]["trainable"], a, yerr=s, fmt="o", capsize=3, label=arm)
    ax.axhline(zero_shot, ls=":", c="gray", label="pretrained, no adapt"); ax.set_xscale("log"); ax.set_xlabel("trainable parameters"); ax.set_ylabel("rotated-MNIST test acc"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/params_vs_acc_{args.mode}.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, g in ms.items(): ax.plot(np.mean([[h["test_acc"] for h in r["hist"]] for r in g["runs"]], 0), label=arm)
    ax.set_xlabel("epoch"); ax.set_ylabel("test acc"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/curves_{args.mode}.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, g in ms.items():
        if arm != "last": ax.semilogy(g["runs"][0]["sv_L1"][:40], label=arm)
    ax.set_xlabel("singular value index"); ax.set_ylabel("sigma of delta W (layer 2)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/delta_spectrum_{args.mode}.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in SW_ARMS:
        Ns = [int(N) for N, d in R["nsweep"].items() if a in d]
        if Ns: ax.plot(Ns, [agg(R["nsweep"][str(N)][a]["runs"], "test_acc")[0] for N in Ns], "o-", label=a)
    ax.set_xscale("log"); ax.set_xlabel("adaptation examples"); ax.set_ylabel("test acc"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/data_sweep_{args.mode}.png", dpi=130); plt.close(fig)
    arms = [a for a in ["lora_r4"] if a in ms] + list(R["ablation"])
    if arms:
        gs_ = {**ms, **R["ablation"]}; fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(range(len(arms)), [agg(gs_[a]["runs"], "test_acc")[0] for a in arms]); ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=20, fontsize=7); ax.set_ylabel("test acc"); fig.tight_layout(); fig.savefig(f"{FIG}/ablation_{args.mode}.png", dpi=130); plt.close(fig)
except Exception as e:
    print("figure error:", e)
sr = new_run("summary", dict(CFG, stage="summary"))
try:
    sr.log({"zero_shot_rot_acc": zero_shot, **{f"summary_test_acc/{a}": agg(g["runs"], "test_acc")[0] for a, g in R["main"].items()}})
    if wandb is not None: sr.log({"results_table": wandb.Table(columns=["arm", "params", "test_acc"], data=[[a, g["runs"][0]["trainable"], agg(g["runs"], "test_acc")[0]] for a, g in R["main"].items()])})
except Exception as e: print("summary log:", e)
sr.finish()
print("DONE %.1f min%s" % ((time.time() - T0) / 60, " (PARTIAL, deadline)" if R["partial"] else ""))
