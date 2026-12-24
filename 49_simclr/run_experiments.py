"""SimCLR experiments on CIFAR-10: pretrain (no labels) -> linear probe on frozen features. Ablations as in the paper:
temperature (Sec 5 / B.9), projection head vs none and h vs z (Sec 4.2, Fig 8), augmentation composition (Sec 3, Fig 5). Random-init encoder = baseline.
usage: python run_experiments.py --tag local --steps 400 [--configs base,tau0.1,...] [--smoke] [--deadline-min M] [--seeds K --seed0 S]"""
import os, sys, json, time, math, argparse, platform, resource, warnings, numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(matmul|encountered).*")   # spurious Accelerate matmul flags on macOS; finiteness is asserted instead
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclr as S
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WANDB_MODE", "offline"); os.environ.setdefault("WANDB_SILENT", "true")
CONFIGS = {  # name: (head, tau, aug)
    "random": (None, 0.5, None), "base": ("mlp", 0.5, "crop_color"),
    "tau0.1": ("mlp", 0.1, "crop_color"), "tau1.0": ("mlp", 1.0, "crop_color"),
    "nohead": (None, 0.5, "crop_color"), "aug_crop": ("mlp", 0.5, "crop"), "aug_color": ("mlp", 0.5, "color")}


def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if platform.system() == "Darwin" else 1e6)   # GB; macOS reports bytes, Linux KB


def run_one(name, a, data, seed, time_cap, probe_cost):
    xtr, ytr, xte, yte = data; head, tau, aug = CONFIGS[name]; rng = np.random.default_rng(seed)
    model = S.SimCLR(rng, a.widths, head, 64, np.float32); opt = S.Adam(model.params()); steps = 0 if name == "random" else a.steps
    try:
        import wandb; run = wandb.init(project="papers-from-scratch", group="49_simclr", name=f"{a.tag}-{name}-s{seed}", dir=HERE, reinit=True,
                                       config=dict(config=name, head=head or "none", tau=tau, aug=aug, steps=steps, batch=a.batch, widths=a.widths, seed=seed, optimizer="adam", lr=a.lr))
    except Exception as e:
        print("wandb unavailable:", e); run = None
    log = lambda d, step: run.log(d, step=step) if run else None
    hist = []; probes = []; t_start = time.time(); ema = None; npre = a.pretrain_n; xp = xtr[:npre]
    prng = np.random.default_rng(seed + 1000); order = prng.permutation(npre); ptr = 0
    pn = a.probe_train; pte = a.probe_test

    def probe(final):
        ntr, nte = (pn, pte) if final else (min(2000, pn), min(2000, pte)); S.recalibrate_bn(model, xp, np.random.default_rng(seed + 7))
        htr, ztr = S.features(model, xtr[:ntr]); hte, zte = S.features(model, xte[:nte])
        ah, th = S.linear_probe(htr, ytr[:ntr], hte, yte[:nte]); r = dict(acc_h=ah, train_acc_h=th, n_train=ntr, n_test=nte)
        if head: r["acc_z"], r["train_acc_z"] = S.linear_probe(ztr, ytr[:ntr], zte, yte[:nte])
        r["h_feat_std"] = float(htr.std(0).mean()); return r

    for step in range(1, steps + 1):
        if time.time() - t_start > time_cap - probe_cost: print(f"  [{name}] time cap hit at step {step - 1}", flush=True); break
        if ptr + a.batch > npre: order = prng.permutation(npre); ptr = 0
        xb = xp[order[ptr:ptr + a.batch]]; ptr += a.batch
        t0 = time.time(); v = np.concatenate([S.augment(xb, rng, aug), S.augment(xb, rng, aug)]); t_aug = time.time() - t0
        lr = a.lr * min(1, step / max(1, a.warmup)) * (0.5 * (1 + math.cos(math.pi * (step - 1) / steps)) * 0.99 + 0.01)
        t1 = time.time(); h, z = model.forward(v, True); loss, dz, st = S.ntxent(z, tau, stats=True); assert np.isfinite(loss), f"non-finite loss at step {step}"
        t2 = time.time(); model.backward(dz); t3 = time.time(); gn = opt.step(lr); t4 = time.time()
        ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss); pn_ = math.sqrt(sum(float((p ** 2).sum()) for _, p, _, _ in model.params()))
        zn = z / np.linalg.norm(z, axis=1, keepdims=True)
        rec = dict(step=step, loss=float(loss), loss_ema=ema, pos_sim=st["pos_sim"], neg_sim=st["neg_sim"], contrastive_top1=st["top1"], lr=lr, grad_norm=gn, param_norm=pn_,
                   step_time=t4 - t0, aug_time=t_aug, fwd_time=t2 - t1, bwd_time=t3 - t2, opt_time=t4 - t3, imgs_per_sec=2 * a.batch / (t4 - t0), rss_gb=rss_mb(),
                   h_std=float(h.std(0).mean()), z_std=float(zn.std(0).mean()), sim_gap=st["pos_sim"] - st["neg_sim"], epoch=step * a.batch / npre)
        hist.append(rec); log(rec, step)
        if step % max(1, a.log_every) == 0 or step == 1: print(f"  [{name}] {step}/{steps} loss {loss:.3f} ema {ema:.3f} pos {st['pos_sim']:.2f} neg {st['neg_sim']:.2f} top1 {st['top1']:.2f} {rec['step_time']:.2f}s/step", flush=True)
        if a.probe_every and step % a.probe_every == 0 and step < steps:
            r = probe(False); r["step"] = step; probes.append(r); log({f"probe_mid_{k}": v for k, v in r.items() if k.startswith("acc")}, step); print(f"  [{name}] mid probe {r}", flush=True)
    t_probe = time.time(); fin = probe(True); fin["step"] = len(hist); fin["probe_time"] = time.time() - t_probe; probes.append(fin)
    if len(hist):  # similarity histograms on the last batch (clean evaluation is below; these are augmented training views)
        if run:
            import wandb as W; log({"pos_sim_hist": W.Histogram(st["pos_sims"]), "neg_sim_hist": W.Histogram(st["neg_sims"][::7])}, len(hist))
    log({"probe_acc_h": fin["acc_h"], **({"probe_acc_z": fin["acc_z"]} if head else {}), "probe_train_acc_h": fin["train_acc_h"], "probe_h_feat_std": fin["h_feat_std"], "train_time_min": (time.time() - t_start) / 60}, len(hist) + 1)
    res = dict(config=name, head=head or "none", tau=tau, aug=aug, seed=seed, steps_done=len(hist), steps_planned=steps, batch=a.batch, pretrain_n=npre, final=fin, probes=probes,
               minutes=(time.time() - t_start) / 60, history=hist, last_pos_sims=st["pos_sims"].tolist()[:256] if hist else [], last_neg_sims=st["neg_sims"][::11].tolist()[:512] if hist else [])
    if run: run.summary.update({"acc_h": fin["acc_h"], "steps_done": len(hist)}); run.finish()
    print(f"[{name} s{seed}] done {len(hist)} steps in {res['minutes']:.1f} min: probe h {fin['acc_h']:.4f}" + (f" z {fin['acc_z']:.4f}" if head else ""), flush=True)
    json.dump(res, open(f"{HERE}/logs/{a.tag}_{name}_s{seed}.json", "w")); return res


def figures(tag):
    import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/logs/{tag}_*_s*.json"))]; R = [r for r in R if "history" in r]
    if not R: return
    by = {}
    for r in R: by.setdefault(r["config"], []).append(r)
    acc = lambda n, k="acc_h": [r["final"][k] for r in by[n] if k in r["final"]]
    ms = lambda v: (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), 0.0)
    sm = lambda y, k=15: np.convolve(y, np.ones(k) / k, "valid") if len(y) > k else np.array(y)
    cfgs = [c for c in CONFIGS if c in by and c != "random"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for c in cfgs:
        h = by[c][0]["history"]; st = [x["step"] for x in h]
        for a_, k in zip(ax.ravel(), ("loss", "contrastive_top1", "pos_sim", "neg_sim")):
            y = sm([x[k] for x in h]); a_.plot(st[:len(y)], y, label=c)
    for a_, k in zip(ax.ravel(), ("NT-Xent loss (note: tau differs, so loss scales differ)", "contrastive top-1 (find the positive among 2N-1)", "mean cosine, positive pairs", "mean cosine, negative pairs")): a_.set_title(k, fontsize=9); a_.set_xlabel("step"); a_.grid(alpha=.3)
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_curves.png", dpi=130); plt.close()
    rnd = ms(acc("random")) if "random" in by else (float("nan"), 0)
    groups = [("temperature (head, crop+color)", ["tau0.1", "base", "tau1.0"], ["0.1", "0.5", "1.0"]), ("projection head", ["nohead", "base"], ["none (loss on h)", "MLP head"]),
              ("augmentation", ["aug_crop", "aug_color", "base"], ["crop+flip", "color only", "crop+color"])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a_, (t, ns, lb) in zip(ax, groups):
        ns2 = [(n, l) for n, l in zip(ns, lb) if n in by]; x = np.arange(len(ns2))
        a_.bar(x - 0.2, [ms(acc(n))[0] for n, _ in ns2], 0.4, yerr=[ms(acc(n))[1] for n, _ in ns2], label="probe on h (encoder)")
        zs = [ms(acc(n, "acc_z"))[0] if acc(n, "acc_z") else 0 for n, _ in ns2]; a_.bar(x + 0.2, zs, 0.4, label="probe on z (after head)")
        a_.axhline(rnd[0], color="k", ls="--", label=f"random-init encoder {rnd[0]:.3f}"); a_.set_xticks(x); a_.set_xticklabels([l for _, l in ns2], fontsize=8); a_.set_title(t, fontsize=9); a_.set_ylim(0.2, None); a_.set_ylabel("linear probe test acc")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_ablations.png", dpi=130); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in cfgs:
        p = by[c][0]["probes"]; ax[0].plot([q["step"] for q in p], [q["acc_h"] for q in p], "o-", label=c)
    ax[0].axhline(rnd[0], color="k", ls="--", label="random init"); ax[0].set_xlabel("step"); ax[0].set_ylabel("probe acc on h (mid points use 2000/2000 images)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    if "base" in by:
        b = by["base"][0]; ax[1].hist(b["last_neg_sims"], bins=40, alpha=.6, density=True, label="negatives"); ax[1].hist(b["last_pos_sims"], bins=40, alpha=.6, density=True, label="positives")
        ax[1].set_title("cosine similarity of z, last training batch (base)", fontsize=9); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_probe_progress.png", dpi=130); plt.close()
    rows = ["| config | head | tau | aug | steps | probe h (mean +- std) | probe z | seeds |", "|---|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        if c in by:
            h, z = ms(acc(c)), ms(acc(c, "acc_z")); rows.append(f"| {c} | {by[c][0]['head']} | {by[c][0]['tau']} | {by[c][0]['aug']} | {int(np.mean([r['steps_done'] for r in by[c]]))} | {h[0]:.4f} +- {h[1]:.4f} | {'%.4f' % z[0] if acc(c, 'acc_z') else '-'} | {len(by[c])} |")
    open(f"{HERE}/logs/{tag}_summary.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
    json.dump({c: dict(acc_h=acc(c), acc_z=acc(c, "acc_z"), steps=[r["steps_done"] for r in by[c]]) for c in by}, open(f"{HERE}/logs/{tag}_results.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="local"); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--configs", default="random,base,tau0.1,tau1.0,nohead,aug_crop,aug_color"); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--pretrain-n", type=int, default=50000)
    ap.add_argument("--probe-train", type=int, default=10000); ap.add_argument("--probe-test", type=int, default=10000); ap.add_argument("--probe-every", type=int, default=0)
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 128]); ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--deadline-min", type=float, default=1e9); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args(); a.widths = tuple(a.widths); os.makedirs(f"{HERE}/logs", exist_ok=True); os.makedirs(f"{HERE}/figures", exist_ok=True)
    if a.smoke: a.tag = "smoke"; a.steps, a.pretrain_n, a.probe_train, a.probe_test, a.probe_every, a.log_every, a.warmup = 3, 1000, 500, 500, 2, 1, 1
    if a.figures_only: figures(a.tag); sys.exit(0)
    data = S.load_cifar(); print("CIFAR-10", data[0].shape, data[2].shape, flush=True); t0 = time.time(); names = a.configs.split(","); jobs = [(c, s) for s in range(a.seed0, a.seed0 + a.seeds) for c in names]
    probe_cost = 0.0
    for i, (c, s) in enumerate(jobs):
        left = a.deadline_min * 60 - (time.time() - t0)
        if left < 30: print("deadline reached, skipping", c, s, flush=True); continue
        cap = left / (len(jobs) - i); r = run_one(c, a, data, s, cap, probe_cost); probe_cost = max(probe_cost, r["final"]["probe_time"] * 1.5)
    figures(a.tag); print(f"total {(time.time() - t0) / 60:.1f} min")
