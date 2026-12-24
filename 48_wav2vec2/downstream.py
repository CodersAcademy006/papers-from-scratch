"""Few-label downstream test on Speech Commands (12 classes): pretrained vs random-init encoder, with n labelled clips per class.
Arms: probe_random (frozen random-init features + ridge probe), probe_pre (frozen pretrained features + ridge probe),
      scratch_ft (random init, whole net trained with the n labels), pre_ft (pretrained init, whole net fine-tuned with the n labels).
Test = speaker-disjoint test split (1287 clips). Ridge lambda picked on the val split (same grid for every arm).
usage: python downstream.py --ckpt ckpt/pre_local.npz --name down_local --ns 5 20 --seeds 2 --ft_steps 100 [--deadline MIN] [--wandb]"""
import argparse, json, os, time
import numpy as np
import data, w2v as W
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--name", default="down"); ap.add_argument("--ns", type=int, nargs="+", default=[5, 20]); ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--ft_steps", type=int, default=100); ap.add_argument("--ft_lr", type=float, default=5e-4); ap.add_argument("--ft_bs", type=int, default=32)
ap.add_argument("--deadline", type=float, default=1e9); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--no_ft", action="store_true"); ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--cache", default=os.environ.get("SC_CACHE", "sc_cache"))
a = ap.parse_args()
summ = json.load(open(a.ckpt.replace("ckpt/", "logs/").replace(".npz", "_summary.json"))); cfg = summ["cfg"]
if a.smoke: a.ns, a.seeds, a.ft_steps = [2], 1, 6
t0 = time.time(); dl = lambda: (time.time() - t0) / 60 > a.deadline
X, y, names, sp = data.load(a.cache); norm = lambda x: ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5)).astype(np.float32)
X = norm(X); tr, va, te = [np.flatnonzero(sp[k]) for k in ("train", "val", "test")]
if a.smoke: te, va = te[:96], va[:48]
Ppre = {k: v for k, v in np.load(a.ckpt).items()}
def fresh(pre, seed, ncls=12):
    P = {k: v.copy() for k, v in Ppre.items()} if pre else W.init(cfg, seed=1000 + seed)
    r = np.random.default_rng(seed); P["head.W"] = (r.standard_normal((cfg["d"], ncls)) * 0.02).astype(np.float32); P["head.b"] = np.zeros(ncls, np.float32); return P
def probe(P, lab):
    f = lambda idx: W.pooled(P, cfg, X[idx]); Ftr, Fva, Fte = f(lab), f(va), f(te); best = max([1, 10, 100, 1000], key=lambda lam: W.ridge_probe(Ftr, y[lab], Fva, y[va], lam))
    return W.ridge_probe(Ftr, y[lab], Fte, y[te], best), best
def acc_of(P, idx):
    return float(np.mean(np.concatenate([W.cls_loss_grads(P, cfg, X[idx[i:i + 64]], y[idx[i:i + 64]], train=False, grad=False)[1] * np.ones(len(idx[i:i + 64])) for i in range(0, len(idx), 64)])))
def finetune(P, lab, seed, curve):
    opt = W.Adam(P); r = np.random.default_rng(seed)
    for s in range(1, a.ft_steps + 1):
        if dl(): break
        b = r.choice(lab, min(a.ft_bs, len(lab)), replace=len(lab) < a.ft_bs); l, ac, G = W.cls_loss_grads(P, cfg, X[b], y[b], seed=seed * 7919 + s)
        gn = opt.step(P, G, W.lr_at(s, a.ft_steps, a.ft_lr, max(1, a.ft_steps // 10)))
        if s % max(1, a.ft_steps // 10) == 0 or s == a.ft_steps: curve.append(dict(step=s, loss=l, acc=ac, grad_norm=gn))
    return acc_of(P, te)
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="48_wav2vec2", name=a.name, config=vars(a), settings=wandb.Settings(console="off"))
res = []; os.makedirs("logs", exist_ok=True)
for n in a.ns:
    for seed in range(a.seed0, a.seed0 + a.seeds):
        if dl(): break
        r = np.random.default_rng(seed); lab = np.concatenate([r.permutation(tr[y[tr] == c])[:n] for c in range(12)]); row = dict(n=n, seed=seed, n_labels=len(lab)); ts = time.time()
        for arm, pre in (("random", False), ("pre", True)):
            P = fresh(pre, seed); acc, lam = probe(P, lab); row[f"probe_{arm}"] = acc; row[f"probe_{arm}_lam"] = lam
        if not a.no_ft:
            for arm, pre in (("scratch", False), ("pre", True)):
                curve = []; row[f"ft_{arm}"] = finetune(fresh(pre, seed), lab, seed, curve); row[f"ft_{arm}_curve"] = curve
        row["secs"] = time.time() - ts; res.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if "curve" not in k}, flush=True)
        if run: run.log({k: v for k, v in row.items() if "curve" not in k and "_lam" not in k}, step=len(res))
        json.dump(dict(args=vars(a), rows=res, minutes=(time.time() - t0) / 60), open(f"logs/{a.name}.json", "w"), indent=1)
if run: run.finish()
