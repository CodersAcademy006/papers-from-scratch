"""Self-supervised pretraining (contrastive + diversity) on UNLABELLED Speech Commands clips (train speakers only).
usage: python pretrain.py --name pre --steps 3000 [--deadline MIN] [--smoke] [--wandb]
Every few hundred steps: val contrastive loss/acc on fixed seeds, and a 10-shot ridge probe on val-speaker features (tracks representation quality)."""
import argparse, json, os, time
import numpy as np
import data, w2v as W
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="pre"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warm", type=int, default=200); ap.add_argument("--deadline", type=float, default=1e9)
ap.add_argument("--C", type=int, default=32); ap.add_argument("--d", type=int, default=64); ap.add_argument("--h", type=int, default=4); ap.add_argument("--ff", type=int, default=192)
ap.add_argument("--L", type=int, default=2); ap.add_argument("--G", type=int, default=2); ap.add_argument("--V", type=int, default=40); ap.add_argument("--dq", type=int, default=64)
ap.add_argument("--K", type=int, default=10); ap.add_argument("--kappa", type=float, default=0.1); ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--pm", type=float, default=0.1); ap.add_argument("--M", type=int, default=4); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--tau0", type=float, default=2.0); ap.add_argument("--tau_min", type=float, default=0.5); ap.add_argument("--tau_decay", type=float, default=0.999)
ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--log_every", type=int, default=25); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--cache", default=os.environ.get("SC_CACHE", "sc_cache"))
a = ap.parse_args()
if a.smoke: a.steps, a.eval_every, a.log_every, a.bs = 12, 6, 2, 8
cfg = {k: getattr(a, k) for k in "C d h ff L G V dq K kappa alpha pm M drop".split()}
t0 = time.time(); dl = lambda: (time.time() - t0) / 60 > a.deadline
X, y, names, sp = data.load(a.cache); norm = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5)
Xtr = norm(X[sp["train"]]).astype(np.float32); Xva = norm(X[sp["val"]]).astype(np.float32); yva = y[sp["val"]]   # labels of the train split are never read here
if a.smoke: Xtr, Xva, yva = Xtr[:64], Xva[:48], yva[:48]
P = W.init(cfg, seed=a.seed); opt = W.Adam(P); nparam = sum(v.size for v in P.values()); print("params", nparam, "frames", W.frames_out(Xtr.shape[1]), flush=True)
os.makedirs("logs", exist_ok=True); os.makedirs("ckpt", exist_ok=True); logf = open(f"logs/{a.name}.jsonl", "w")
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="48_wav2vec2", name=a.name, config={**vars(a), "params": nparam}, settings=wandb.Settings(console="off"))

def evaluate():
    ls, ac, pp = [], [], []
    for i in range(0, min(len(Xva), 192), 32):
        l, aux, _ = W.loss_grads(P, cfg, Xva[i:i + 32], 1000 + i, a.tau_min, grad=False, train=False); ls.append(l); ac.append(aux["acc"]); pp.append(aux["ppl"])
    F = W.pooled(P, cfg, Xva); r = np.random.default_rng(0); tr = np.concatenate([r.permutation(np.flatnonzero(yva == c))[:min(6, (yva == c).sum() // 2)] for c in np.unique(yva)])
    te = np.setdiff1d(np.arange(len(yva)), tr); return dict(val_loss=float(np.mean(ls)), val_acc=float(np.mean(ac)), val_ppl=float(np.mean(pp)), probe_acc=W.ridge_probe(F[tr], yva[tr], F[te], yva[te]))

n = len(Xtr); order = np.random.default_rng(a.seed).permutation(n); pos = 0; tau = a.tau0; rows = []; ev = {}
for step in range(1, a.steps + 1):
    if dl(): print("deadline reached at step", step, flush=True); break
    if pos + a.bs > n: order = np.random.default_rng(a.seed + step).permutation(n); pos = 0
    xb = Xtr[order[pos:pos + a.bs]]; pos += a.bs; ts = time.time(); lr = W.lr_at(step, a.steps, a.lr, a.warm)
    loss, aux, G = W.loss_grads(P, cfg, xb, a.seed * 100000 + step, tau); t_fb = time.time() - ts
    gn = opt.step(P, G, lr); tau = max(a.tau_min, tau * a.tau_decay); dt = time.time() - ts
    if step % a.log_every == 0 or step == 1:
        gnorm = lambda pre: float(np.sqrt(sum((G[k] ** 2).sum() for k in G if k.startswith(pre))))
        row = dict(step=step, loss=loss, lm=aux["lm"], ld=aux["ld"], acc=aux["acc"], ppl=aux["ppl"], pbar_ent=aux["pbar_ent"], feat_std=aux["feat_std"], margin=aux["margin"],
                   mask_frac=aux["mask_frac"], dup_frac=aux["dup_frac"], tau=tau, lr=lr, grad_norm=gn, gn_conv=gnorm("conv"), gn_ctx=gnorm("e"), gn_quant=gnorm("q") + gnorm("cb"),
                   w_norm=float(np.sqrt(sum((v ** 2).sum() for v in P.values()))), step_s=dt, fb_s=t_fb, clips_s=a.bs / dt, elapsed_min=(time.time() - t0) / 60)
        if step % a.eval_every == 0 or step == a.steps: ev = evaluate(); row.update(ev)
        rows.append(row); logf.write(json.dumps(row) + "\n"); logf.flush()
        if run:
            lg = {k: v for k, v in row.items() if k != "step"}
            if step % (a.log_every * 8) == 0: lg["code_usage_hist"] = wandb.Histogram(aux["hard"].reshape(-1, cfg["G"], cfg["V"]).mean(0).reshape(-1))
            run.log(lg, step=step)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k in ("step", "loss", "lm", "ld", "acc", "ppl", "tau", "val_loss", "val_acc", "probe_acc", "clips_s", "grad_norm")), flush=True)
np.savez(f"ckpt/{a.name}.npz", **P); json.dump(dict(args=vars(a), cfg=cfg, params=nparam, final=rows[-1] if rows else None, minutes=(time.time() - t0) / 60), open(f"logs/{a.name}_summary.json", "w"), indent=1)
if run: run.finish()
print("done", (time.time() - t0) / 60, "min")
