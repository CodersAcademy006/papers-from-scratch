"""CLIP toy run on CIFAR-10 image / caption pairs. Pretrain with symmetric InfoNCE (no class labels in the loss, only caption text), then evaluate
zero-shot classification with prompt templates and a supervised linear probe on the same frozen encoder. Ablations: fixed temperature, one caption template.
usage: python run_experiments.py --tag local --steps 1500 [--configs random,base,fixed_tau,one_template] [--smoke] [--deadline-min M] [--seeds K]"""
import os, sys, json, time, math, argparse, platform, resource, warnings, numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(matmul|encountered).*")   # spurious Accelerate matmul flags on macOS; finiteness is asserted instead
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclr as S, clip as C
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("WANDB_MODE", "offline"); os.environ.setdefault("WANDB_SILENT", "true")
CONFIGS = {  # name: dict(fixed temperature?, templates, synonym prob, steps?)
    "random": dict(fixed=False, T=C.TRAIN_T, syn=0.5, train=False), "base": dict(fixed=False, T=C.TRAIN_T, syn=0.5, train=True),
    "fixed_tau": dict(fixed=True, T=C.TRAIN_T, syn=0.5, train=True), "one_template": dict(fixed=False, T=C.TRAIN_T[:1], syn=0.0, train=True)}


def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if platform.system() == "Darwin" else 1e6)   # GB; macOS reports bytes, Linux KB


def aug_img(xu8, rng):
    """CLIP trains with a random square crop only (Sec 2.5). Crop area 0.5-1, bilinear back to 32x32, no flip."""
    x = S.crop_resize_flip(xu8.astype(np.float32) / 255, rng, scale=(0.5, 1.0), flip=False)
    return np.ascontiguousarray(((x - S.MEAN) / S.STD).transpose(0, 3, 1, 2))


def evaluate(model, xtr, ytr, xte, yte, ntr, nte, rng, full):
    S.recalibrate_bn(model.img, xtr, rng)   # BN running stats from clean batches (the stats learned on cropped views differ slightly)
    zte, hte = embed_images(model, xte[:nte]); y = yte[:nte]; r = {f"zs_{p}": C.zero_shot(model, zte, y, p) for p in (C.PROTOCOLS if full else ("held_ens", "plain"))}
    if full:
        W = C.class_prototypes(model, C.HELD_T); pred = (zte @ W.T).argmax(1); r["zs_per_class"] = [float((pred[y == c] == c).mean()) for c in range(10)]
        r["zs_confusion"] = np.bincount(y * 10 + pred, minlength=100).reshape(10, 10).tolist()
        r["zs_top3"] = float((np.argsort(-(zte @ W.T), 1)[:, :3] == y[:, None]).any(1).mean())
    _, htr = embed_images(model, xtr[:ntr]); acc, tr_acc = S.linear_probe(htr, ytr[:ntr], hte, y); r.update(probe_acc=acc, probe_train_acc=tr_acc, n_train=ntr, n_test=nte, h_feat_std=float(htr.std(0).mean()))
    return r, zte, hte


embed_images = C.embed_images


def run_one(name, a, data, seed, time_cap, eval_cost):
    xtr, ytr, xte, yte = data; cf = CONFIGS[name]; rng = np.random.default_rng(seed); steps = a.steps if cf["train"] else 0
    model = C.CLIP(rng, a.widths, fixed_scale=cf["fixed"]); opt = S.Adam(model.params(), wd=a.wd); npre = a.pretrain_n
    try:
        import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="45_clip", name=f"{a.tag}-{name}-s{seed}", dir=HERE, reinit=True,
                                       config=dict(config=name, steps=steps, batch=a.batch, widths=a.widths, seed=seed, lr=a.lr, fixed_tau=cf["fixed"], n_templates=len(cf["T"]), syn_p=cf["syn"], optimizer="adam"))
    except Exception as e:
        print("wandb unavailable:", e); run = None
    log = lambda d, step: run.log(d, step=step) if run else None
    hist, mids = [], []; t_start = time.time(); ema = None; prng = np.random.default_rng(seed + 1000); order = prng.permutation(npre); ptr = 0; st = None
    for step in range(1, steps + 1):
        if time.time() - t_start > time_cap - eval_cost: print(f"  [{name}] time cap hit at step {step - 1}", flush=True); break
        if ptr + a.batch > npre: order = prng.permutation(npre); ptr = 0
        ix = order[ptr:ptr + a.batch]; ptr += a.batch
        t0 = time.time(); xb = aug_img(xtr[ix], rng); ids, eos = C.encode_text(C.sample_captions(ytr[ix], rng, cf["T"], cf["syn"])); t_data = time.time() - t0
        lr = a.lr * min(1, step / max(1, a.warmup)) * (0.5 * (1 + math.cos(math.pi * (step - 1) / steps)) * 0.99 + 0.01)
        model.zero_grad(); t1 = time.time(); zi = model.image_forward(xb, True); t_fi = time.time() - t1; t1b = time.time(); zt = model.text_forward(ids, eos); t_ft = time.time() - t1b
        loss, dzi, dzt, dls, st = C.clip_loss(zi, zt, model.P["ls"][0], stats=True); assert np.isfinite(loss), f"non-finite loss at step {step}"
        t2 = time.time(); model.G["ls"][0] += dls; model.image_backward(dzi); model.text_backward(dzt); t3 = time.time()
        gn_img = math.sqrt(sum(float((gd[k] ** 2).sum()) for _, _, gd, k in model.img.params())); gn_txt = math.sqrt(sum(float((v ** 2).sum()) for k, v in model.G.items() if k not in ("Wi", "ls")))
        gn = opt.step(lr)
        if "ls" in model.P: model.P["ls"][0] = min(model.P["ls"][0], math.log(100))   # paper: clip the scale at 100
        t4 = time.time(); ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss)
        zin = zi / np.linalg.norm(zi, axis=1, keepdims=True); ztn = zt / np.linalg.norm(zt, axis=1, keepdims=True)
        rec = dict(step=step, loss=float(loss), loss_ema=ema, loss_i2t=st["loss_i2t"], loss_t2i=st["loss_t2i"], acc_i2t=st["acc_i2t"], acc_t2i=st["acc_t2i"], pos_sim=st["pos_sim"], neg_sim=st["neg_sim"],
                   sim_gap=st["pos_sim"] - st["neg_sim"], logit_scale=float(np.exp(model.P["ls"][0])), temperature=float(np.exp(-model.P["ls"][0])), lr=lr, grad_norm=gn, grad_norm_img=gn_img,
                   grad_norm_txt=gn_txt, param_norm=math.sqrt(sum(float((p ** 2).sum()) for _, p, _, _ in model.params())), img_emb_std=float(zin.std(0).mean()), txt_emb_std=float(ztn.std(0).mean()),
                   img_txt_cos_mean=float((zin * ztn).sum(1).mean()), step_time=t4 - t0, data_time=t_data, fwd_img_time=t_fi, fwd_txt_time=t_ft, bwd_time=t3 - t2, opt_time=t4 - t3,
                   pairs_per_sec=a.batch / (t4 - t0), rss_gb=rss_mb(), epoch=step * a.batch / npre)
        hist.append(rec); log(rec, step)
        if step % max(1, a.log_every) == 0 or step == 1: print(f"  [{name}] {step}/{steps} loss {loss:.3f} ema {ema:.3f} acc i2t {st['acc_i2t']:.2f} t2i {st['acc_t2i']:.2f} tau {rec['temperature']:.3f} {rec['step_time']:.2f}s/step", flush=True)
        if a.eval_every and step % a.eval_every == 0 and step < steps:
            r, _, _ = evaluate(model, xtr[:npre], ytr[:npre], xte, yte, 2000, 2000, np.random.default_rng(seed + 7), False); r["step"] = step; mids.append(r)
            log({f"mid_{k}": v for k, v in r.items() if k.startswith(("zs_", "probe_acc"))}, step); print(f"  [{name}] mid eval {r}", flush=True)
    t_e = time.time(); fin, zte, hte = evaluate(model, xtr[:npre], ytr[:npre], xte, yte, a.probe_train, a.probe_test, np.random.default_rng(seed + 7), True); fin["step"] = len(hist); fin["eval_time"] = time.time() - t_e
    if len(hist) and run:
        import wandb as W; log({"pos_sim_hist": W.Histogram(st["pos_sims"]), "neg_sim_hist": W.Histogram(st["neg_sims"][::7]), "zs_confusion": W.Table(data=fin["zs_confusion"], columns=C.CLASSES)}, len(hist))
    log({k: v for k, v in fin.items() if k.startswith(("zs_", "probe_")) and not isinstance(v, list)}, len(hist) + 1)
    res = dict(config=name, seed=seed, steps_done=len(hist), steps_planned=steps, batch=a.batch, pretrain_n=npre, final=fin, mids=mids, minutes=(time.time() - t_start) / 60, history=hist,
               last_pos_sims=st["pos_sims"].tolist()[:256] if st else [], last_neg_sims=st["neg_sims"][::11].tolist()[:512] if st else [])
    if name == "base" and seed == a.seed0:   # qualitative: top-3 zero-shot predictions for 12 test images; the embeddings are saved for the figure
        W_ = C.class_prototypes(model, C.HELD_T); sc = zte[:12] @ W_.T; res["qual"] = dict(idx=list(range(12)), true=yte[:12].tolist(), top3=np.argsort(-sc, 1)[:, :3].tolist(), score=np.sort(-sc, 1)[:, :3].tolist())
    if run: run.summary.update({"zs_held_ens": fin["zs_held_ens"], "probe_acc": fin["probe_acc"], "steps_done": len(hist)}); run.finish()
    print(f"[{name} s{seed}] done {len(hist)} steps in {res['minutes']:.1f} min: zero-shot(held-out ens) {fin['zs_held_ens']:.4f} plain {fin['zs_plain']:.4f} probe {fin['probe_acc']:.4f}", flush=True)
    json.dump(res, open(f"{HERE}/logs/{a.tag}_{name}_s{seed}.json", "w")); return res


def figures(tag):
    import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/logs/{tag}_*_s*.json"))]; R = [r for r in R if "history" in r]
    if not R: return
    by = {}
    for r in R: by.setdefault(r["config"], []).append(r)
    ms = lambda v: (float(np.mean(v)), float(np.std(v))) if len(v) else (float("nan"), 0.0)
    f_ = lambda n, k: [r["final"][k] for r in by[n]]
    sm = lambda y, k=15: np.convolve(y, np.ones(k) / k, "valid") if len(y) > k else np.array(y)
    cfgs = [c for c in CONFIGS if c in by and c != "random"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for c in cfgs:
        h = by[c][0]["history"]; st = [x["step"] for x in h]
        for a_, k in zip(ax.ravel(), ("loss", "acc_i2t", "acc_t2i", "temperature", "pos_sim", "neg_sim")):
            y = sm([x[k] for x in h]); a_.plot(st[:len(y)], y, label=c)
    for a_, k in zip(ax.ravel(), ("symmetric InfoNCE loss", "in-batch image->text top-1", "in-batch text->image top-1", "temperature 1/exp(ls)", "mean cosine, matching pairs", "mean cosine, non-matching pairs")): a_.set_title(k, fontsize=9); a_.set_xlabel("step"); a_.grid(alpha=.3)
    ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_curves.png", dpi=130); plt.close()
    # main comparison: zero-shot protocols vs linear probe vs random-init probe vs chance
    protos = [("zs_held_ens", "zero-shot\nheld-out template ensemble"), ("zs_held_single", "zero-shot\nsingle held-out template"), ("zs_plain", "zero-shot\n'a {}.'"), ("zs_train_ens", "zero-shot\ntrain template ensemble"), ("zs_all_names", "zero-shot\nheld-out x synonyms")]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); x = np.arange(len(protos) + 1); w = 0.8 / max(1, len(cfgs))
    for i, c in enumerate(cfgs):
        v = [ms(f_(c, k)) for k, _ in protos] + [ms(f_(c, "probe_acc"))]; ax[0].bar(x + i * w, [a for a, _ in v], w, yerr=[b for _, b in v], label=c)
    if "random" in by:
        ax[0].axhline(ms(f_("random", "probe_acc"))[0], color="k", ls="--", label=f"random-init encoder, linear probe {ms(f_('random', 'probe_acc'))[0]:.3f}")
    ax[0].axhline(0.1, color="gray", ls=":", label="chance 0.1"); ax[0].set_xticks(x + w * (len(cfgs) - 1) / 2); ax[0].set_xticklabels([l for _, l in protos] + ["supervised\nlinear probe (h)"], fontsize=6); ax[0].legend(fontsize=6); ax[0].set_ylabel("CIFAR-10 test accuracy"); ax[0].set_title("zero-shot (no labels at test) vs linear probe (50000 labels)", fontsize=9)
    if "base" in by:
        pc = np.mean([r["final"]["zs_per_class"] for r in by["base"]], 0); ax[1].bar(np.arange(10), pc); ax[1].set_xticks(np.arange(10)); ax[1].set_xticklabels(C.CLASSES, rotation=45, fontsize=7); ax[1].set_title("base: zero-shot accuracy per class (held-out ensemble)", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_zeroshot_vs_probe.png", dpi=130); plt.close()
    if "base" in by:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5)); Cm = np.array(by["base"][0]["final"]["zs_confusion"], float); Cm /= Cm.sum(1, keepdims=True); im = ax[0].imshow(Cm, cmap="Blues")
        ax[0].set_xticks(range(10)); ax[0].set_xticklabels(C.CLASSES, rotation=60, fontsize=6); ax[0].set_yticks(range(10)); ax[0].set_yticklabels(C.CLASSES, fontsize=6); ax[0].set_title("zero-shot confusion (rows true, cols predicted)", fontsize=9)
        b = by["base"][0]; ax[1].hist(b["last_neg_sims"], bins=40, alpha=.6, density=True, label="non-matching"); ax[1].hist(b["last_pos_sims"], bins=40, alpha=.6, density=True, label="matching"); ax[1].legend(); ax[1].set_title("cosine(image, caption), last training batch", fontsize=9)
        for c in cfgs:
            p = by[c][0]["mids"] + [dict(step=by[c][0]["final"]["step"], zs_held_ens=by[c][0]["final"]["zs_held_ens"])]; ax[2].plot([q["step"] for q in p], [q["zs_held_ens"] for q in p], "o-", label=c)
        ax[2].set_xlabel("step"); ax[2].set_ylabel("zero-shot acc (mid points: 2000 test images)"); ax[2].legend(fontsize=7); ax[2].grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_confusion_progress.png", dpi=130); plt.close()
        q = b.get("qual")
        if q:
            xte = S.load_cifar()[2]; fig, ax = plt.subplots(2, 6, figsize=(13, 5.5))
            for a_, i in zip(ax.ravel(), q["idx"]):
                a_.imshow(xte[i]); a_.axis("off"); t = q["top3"][i]; ok = t[0] == q["true"][i]
                a_.set_title(f"true: {C.CLASSES[q['true'][i]]}\n" + "\n".join(f"{j + 1}. {C.CLASSES[c]}" for j, c in enumerate(t)), fontsize=7, color="green" if ok else "red")
            plt.suptitle("zero-shot top-3 predictions, first 12 CIFAR-10 test images (green = top-1 correct)", fontsize=9); plt.tight_layout(); plt.savefig(f"{HERE}/figures/{tag}_qualitative.png", dpi=130); plt.close()
    rows = ["| config | steps | zs held-out ens | zs 1 held-out template | zs 'a {}.' | zs train ens | zs held-out x synonyms | zs top-3 | linear probe (h) | final tau | seeds |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        if c in by:
            g = lambda k: "%.4f +- %.4f" % ms(f_(c, k)); tau = np.mean([r["history"][-1]["temperature"] for r in by[c] if r["history"]]) if c != "random" else float("nan")
            rows.append(f"| {c} | {int(np.mean([r['steps_done'] for r in by[c]]))} | {g('zs_held_ens')} | {g('zs_held_single')} | {g('zs_plain')} | {g('zs_train_ens')} | {g('zs_all_names')} | {g('zs_top3')} | {g('probe_acc')} | {tau:.3f} | {len(by[c])} |")
    open(f"{HERE}/logs/{tag}_summary.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
    json.dump({c: {k: f_(c, k) for k in ("zs_held_ens", "zs_held_single", "zs_plain", "zs_train_ens", "zs_all_names", "zs_top3", "probe_acc")} | dict(steps=[r["steps_done"] for r in by[c]]) for c in by}, open(f"{HERE}/logs/{tag}_results.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="local"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--configs", default="random,base,fixed_tau,one_template"); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-6); ap.add_argument("--warmup", type=int, default=50); ap.add_argument("--pretrain-n", type=int, default=50000)
    ap.add_argument("--probe-train", type=int, default=50000); ap.add_argument("--probe-test", type=int, default=10000); ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128, 128]); ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--deadline-min", type=float, default=1e9); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args(); a.widths = tuple(a.widths); os.makedirs(f"{HERE}/logs", exist_ok=True); os.makedirs(f"{HERE}/figures", exist_ok=True)
    if a.smoke: a.tag = "smoke"; a.steps, a.pretrain_n, a.probe_train, a.probe_test, a.eval_every, a.log_every, a.warmup, a.batch = 4, 1000, 500, 500, 2, 1, 1, 64
    if a.figures_only: figures(a.tag); sys.exit(0)
    data = S.load_cifar(); print("CIFAR-10", data[0].shape, data[2].shape, "vocab", len(C.VOCAB), flush=True); t0 = time.time(); names = a.configs.split(","); jobs = [(c, s) for s in range(a.seed0, a.seed0 + a.seeds) for c in names]
    eval_cost = 0.0
    for i, (c, s) in enumerate(jobs):
        left = a.deadline_min * 60 - (time.time() - t0)
        if left < 30: print("deadline reached, skipping", c, s, flush=True); continue
        cap = left / (len(jobs) - i); r = run_one(c, a, data, s, cap, eval_cost); eval_cost = max(eval_cost, r["final"]["eval_time"] * 1.5)
    figures(a.tag); print(f"total {(time.time() - t0) / 60:.1f} min")
