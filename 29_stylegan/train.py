"""Train the scaled-down StyleGAN on real MNIST 16x16. variants: nomap (w = pixelnorm z, no mixing), map (mapping net, no mixing), map_mix (mapping + mixing reg).
Writes logs/train_<tag>.log, logs/history_<tag>.json, logs/final_<tag>.json, figures/*_<tag>.png, checkpoints/<tag>.npz (gitignored).
--smoke runs every code path (train, eval, wandb, final eval, figures, checkpoint) for a few steps on real data."""
import argparse, json, os, sys, time, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mnist_data import load_mnist16
from stylegan import Generator, Discriminator, Adam, d_loss_and_grads, g_loss_dx
import metrics, figs

warnings.filterwarnings("ignore", category=RuntimeWarning)   # macOS Accelerate float32 matmul raises spurious FP-flag warnings; outputs are finite (asserted below)
HERE = os.path.dirname(os.path.abspath(__file__)); FIG, LOG, CK, DATA = (os.path.join(HERE, d) for d in ("figures", "logs", "checkpoints", "data"))
VARIANTS = {"nomap": dict(use_map=False, mix=0.0), "map": dict(use_map=True, mix=0.0), "map_mix": dict(use_map=True, mix=0.9)}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="map_mix", choices=list(VARIANTS)); p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=32); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--map-lrmul", type=float, default=0.1)
    p.add_argument("--zdim", type=int, default=32); p.add_argument("--n-map", type=int, default=4); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=500); p.add_argument("--deadline-sec", type=float, default=1e9)
    p.add_argument("--tag", default=None); p.add_argument("--smoke", action="store_true"); p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-project", default="papers-from-scratch"); p.add_argument("--wandb-group", default="29_stylegan")
    a = p.parse_args(argv); a.tag = a.tag or f"{a.variant}_s{a.seed}"; return a


def get_clf(Xtr, ytr, Xte, yte):
    path = os.path.join(DATA, "clf.npz"); os.makedirs(DATA, exist_ok=True); c = metrics.Clf(np.random.default_rng(0))
    if os.path.exists(path):
        d = np.load(path); c.W1, c.b1, c.W2, c.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
    else:
        c.fit(Xtr, ytr, np.random.default_rng(0)); np.savez(path, W1=c.W1, b1=c.b1, W2=c.W2, b2=c.b2)
    return c, float((c.predict(Xte) == yte).mean())


def init_wandb(a, config):
    if a.no_wandb: return None
    import wandb
    try: return wandb.init(project=a.wandb_project, entity="srjnupadhyay-pune-university", group=a.wandb_group, name=a.tag, config=config, reinit=True, settings=wandb.Settings(init_timeout=60))
    except Exception as e:  # documented fallback, printed loudly
        print(f"WANDB ONLINE FAILED ({e}); falling back to OFFLINE", flush=True); os.environ["WANDB_MODE"] = "offline"
        return wandb.init(project=a.wandb_project, entity="srjnupadhyay-pune-university", group=a.wandb_group, name=a.tag, config=dict(config, wandb_fallback="offline"), reinit=True)


def gnorm(params): return float(np.sqrt(sum((g[k].astype(np.float64) ** 2).sum() for _, _, g, k in params)))
def wnorm(params): return float(np.sqrt(sum((p.astype(np.float64) ** 2).sum() for _, p, _, _ in params)))


def train(a):
    t0 = time.time(); [os.makedirs(d, exist_ok=True) for d in (FIG, LOG, CK)]; V = VARIANTS[a.variant]
    Xtr, ytr, Xte, yte = load_mnist16(); clf, clf_acc = get_clf(Xtr, ytr, Xte, yte)
    if a.smoke: a.steps, a.eval_every, a.tag = 6, 3, a.tag + "_smoke"
    rng = np.random.default_rng(a.seed + 1); S = a.smoke   # smoke: tiny eval sizes so the whole path runs in about a minute
    N_EV, N_PPL, N_FIN, N_FPPL, N_MIX = (100, 40, 200, 60, 60) if S else (1000, 200, 3000, 500, 600)
    G = Generator(np.random.default_rng(a.seed), zdim=a.zdim, dw=a.zdim, n_map=a.n_map, use_map=V["use_map"]); D = Discriminator(np.random.default_rng(a.seed + 100))
    optG = Adam(a.lr, lrmul={"map.": a.map_lrmul}); optD = Adam(a.lr)
    config = dict(vars(a), **V, nG=sum(p.size for _, p, _, _ in G.params()), nD=sum(p.size for _, p, _, _ in D.params()), clf_test_acc=clf_acc, paper="arXiv:1812.04948")
    run = init_wandb(a, config); logf = open(os.path.join(LOG, f"train_{a.tag}.log"), "w")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(json.dumps(config, default=str)); fd_floor = metrics.frechet(clf.feat(Xtr[:2000]), clf.feat(Xte[:2000]))  # floor uses 2000 each; log(f"clf test acc {clf_acc:.4f}; FD(real train, real test) floor {fd_floor:.3f}")
    Xreal_feat = clf.feat(Xte[:N_EV]); w_avg = np.zeros((1, a.zdim), np.float32)
    hist = {k: [] for k in ("step", "d_loss", "g_loss", "fd", "ppl", "class_entropy", "class_conf", "noise_B_abs", "sec")}; hist["fd_floor"] = fd_floor; stopped = False
    def do_eval(step):
        g = np.random.default_rng(999); X = metrics.gen_batches(G, N_EV, g); fd = metrics.frechet(Xreal_feat, clf.feat(X)); ent, conf, h = metrics.class_stats(clf, X)
        pp = metrics.ppl(G, clf, np.random.default_rng(5), n=N_PPL); nb = float(np.mean([np.abs(l.p["B"]).mean() for l in G.noise_layers]))
        for k, v in (("step", step), ("fd", fd), ("ppl", pp), ("class_entropy", ent), ("class_conf", conf), ("noise_B_abs", nb), ("sec", time.time() - t0)): hist[k].append(v)
        log(f"EVAL step {step:6d} FD {fd:8.3f} PPL {pp:9.1f} class-entropy {ent:.3f}/{np.log(10):.3f} conf {conf:.3f} |B| {nb:.4f} | {time.time() - t0:.0f}s")
        if run: import wandb; run.log({"eval/fd": fd, "eval/ppl": pp, "eval/class_entropy": ent, "eval/class_conf": conf, "eval/fd_over_floor": fd / max(fd_floor, 1e-9),
                                       "eval/class_hist": wandb.Histogram(np.arange(10).repeat((h * 1000).astype(int)))}, step=step)
    do_eval(0); step = 0; dl = gl = 0.0
    while step < a.steps:
        ts = time.time(); idx = rng.integers(0, len(Xtr), a.bs); xr = Xtr[idx]
        z = rng.standard_normal((a.bs, a.zdim)).astype(np.float32)
        if rng.uniform() < V["mix"]: xf = G.forward(z, rng.standard_normal((a.bs, a.zdim)).astype(np.float32), int(rng.integers(1, G.L)))   # one random crossover per batch
        else: xf = G.forward(z)
        dl, dr, df = d_loss_and_grads(D, xr, xf); optD.step(D.params("D.")); gD = gnorm(D.params("D."))
        gl, dx = g_loss_dx(D, xf); G.backward(dx); gG_map = gnorm([q for q in G.params() if q[0].startswith("map.")]) if G.use_map else 0.0; gG = gnorm(G.params()); optG.step(G.params())
        w_avg = 0.995 * w_avg + 0.005 * G.w.mean(0, keepdims=True) if step else G.w.mean(0, keepdims=True); step += 1
        if not (np.isfinite(dl) and np.isfinite(gl) and np.isfinite(xf).all()): raise FloatingPointError(f"non-finite at step {step}")
        dt = time.time() - ts
        if run and (step % 20 == 0 or step == 1):
            Bs = np.concatenate([l.p["B"] for l in G.noise_layers]); sc = np.concatenate([l.p["b"][:l.p["b"].size // 2] for l in G.A]); import wandb
            run.log({"train/d_loss": dl, "train/g_loss": gl, "train/d_real_logit": float(dr.mean()), "train/d_fake_logit": float(df.mean()), "train/d_acc": float(((dr > 0).mean() + (df < 0).mean()) / 2),
                     "train/grad_norm_D": gD, "train/grad_norm_G": gG, "train/grad_norm_map": gG_map, "train/weight_norm_G": wnorm(G.params()), "train/weight_norm_D": wnorm(D.params("D.")),
                     "train/noise_B_abs_mean": float(np.abs(Bs).mean()), "train/style_scale_bias_mean": float(sc.mean()), "train/fake_pixel_std": float(xf.std()), "train/fake_pixel_mean": float(xf.mean()),
                     "train/w_avg_norm": float(np.linalg.norm(w_avg)), "train/step_sec": dt, "train/throughput_img_per_s": a.bs / dt, "train/lr": a.lr, "train/elapsed_sec": time.time() - t0,
                     "train/noise_B_hist": wandb.Histogram(Bs), "train/style_scale_bias_hist": wandb.Histogram(sc)}, step=step)
        if step % a.eval_every == 0: do_eval(step); hist["d_loss"].append(dl); hist["g_loss"].append(gl)
        if step % 200 == 0: log(f"step {step:6d} D {dl:.3f} G {gl:.3f} gnD {gD:.2f} gnG {gG:.2f} {dt * 1000:.0f}ms/step")
        if time.time() - t0 > a.deadline_sec: log(f"DEADLINE {a.deadline_sec}s hit at step {step}; saving partial run"); stopped = True; break
    if hist["step"][-1] != step: do_eval(step); hist["d_loss"].append(dl); hist["g_loss"].append(gl)
    # final evaluation, bigger samples
    g = np.random.default_rng(777); X = metrics.gen_batches(G, N_FIN, g); fd = metrics.frechet(clf.feat(Xte[:N_FIN]), clf.feat(X)); ent, conf, h = metrics.class_stats(clf, X)
    fin = dict(tag=a.tag, variant=a.variant, seed=a.seed, steps=step, fd=fd, fd_floor=fd_floor, ppl=metrics.ppl(G, clf, np.random.default_rng(6), n=N_FPPL), class_entropy=ent, class_conf=conf,
               class_hist=h.tolist(), mixing=metrics.mixing_ownership(G, clf, np.random.default_rng(7), n=N_MIX), noise_pixel_std=metrics.noise_effect(G, np.random.default_rng(8))[0], stopped_by_deadline=stopped, sec=time.time() - t0)
    for psi in (0.7, 0.4): fin[f"fd_psi{psi}"] = metrics.frechet(clf.feat(Xte[:N_FIN]), clf.feat(metrics.gen_batches(G, N_FIN, np.random.default_rng(9), psi=psi, w_avg=w_avg)))
    log("FINAL " + json.dumps(fin)); json.dump(fin, open(os.path.join(LOG, f"final_{a.tag}.json"), "w"), indent=1); json.dump(dict(hist, config=config), open(os.path.join(LOG, f"history_{a.tag}.json"), "w"), default=float)
    np.savez(os.path.join(CK, f"{a.tag}.npz"), w_avg=w_avg, **{n: p for n, p, _, _ in G.params() + D.params("D.")})
    fr = np.random.default_rng(11); figs.save_samples(G, fr, os.path.join(FIG, f"samples_{a.tag}.png")); figs.save_mixing(G, fr, os.path.join(FIG, f"mixing_{a.tag}.png"), a.tag)
    figs.save_noise(G, fr, os.path.join(FIG, f"noise_{a.tag}.png"), a.tag); figs.save_truncation(G, w_avg, fr, os.path.join(FIG, f"truncation_{a.tag}.png"), a.tag)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6)); s = hist["step"]
    ax[0].plot(s, hist["fd"], "o-"); ax[0].axhline(fd_floor, c="gray", ls="--", label="real-vs-real floor"); ax[0].set(xlabel="step", ylabel="Frechet dist (classifier features)", title="FD, lower is better"); ax[0].legend(fontsize=7)
    ax[1].plot(s[1:], hist["d_loss"], label="D"); ax[1].plot(s[1:], hist["g_loss"], label="G"); ax[1].set(xlabel="step", title="loss at eval steps"); ax[1].legend(fontsize=7)
    ax[2].plot(s, hist["ppl"], "o-", label="PPL"); ax2 = ax[2].twinx(); ax2.plot(s, hist["noise_B_abs"], "r.-"); ax2.set_ylabel("mean |noise scale B|", color="r"); ax[2].set(xlabel="step", title="PPL and learned noise strength")
    fig.suptitle(a.tag, fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"training_curve_{a.tag}.png"), dpi=120); plt.close(fig)
    if run: [run.summary.__setitem__(f"final/{k}", v) for k, v in fin.items() if isinstance(v, (int, float))]; run.finish()
    log(f"done {time.time() - t0:.0f}s"); return fin


if __name__ == "__main__": train(get_args())
