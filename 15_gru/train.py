"""Train the GRU encoder-decoder (paper 15) on the shared Europarl de->en short-pair corpus. Adadelta (paper), grad-clip, greedy decode BLEU on val.
usage: python train.py [--smoke] [--epochs N] [--deadline MIN] [--out DIR]"""
import sys, json, time, math, collections, argparse, numpy as np
from gru_nmt import init, loss_grads, greedy
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--deadline", type=float, default=100); ap.add_argument("--out", default="logs"); ap.add_argument("--data", default="data")
ap.add_argument("--H", type=int, default=256); ap.add_argument("--E", type=int, default=128); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--wandb", action="store_true"); a = ap.parse_args(); t0 = time.time()
vocab = json.load(open(f"{a.data}/vocab.json")); si = {w: i for i, w in enumerate(vocab["src"])}; ti = {w: i for i, w in enumerate(vocab["tgt"])}
def load(n, lim=None):
    rows = [l.rstrip("\n").split("\t") for l in open(f"{a.data}/{n}.tsv", encoding="utf8")][:lim]; return [(d.split(), e.split()) for d, e in rows]
lim = 256 if a.smoke else None; train, val = load("train", lim), load("val", 128 if a.smoke else 500)
def batch(pairs):
    B = len(pairs); Ts = max(len(d) for d, _ in pairs); Tt = max(len(e) for _, e in pairs) + 1
    src = np.zeros((B, Ts), int); sm = np.zeros((B, Ts)); tout = np.zeros((B, Tt), int); tm = np.zeros((B, Tt))
    for i, (d, e) in enumerate(pairs):
        src[i, :len(d)] = [si.get(w, 3) for w in d]; sm[i, :len(d)] = 1
        ids = [ti.get(w, 3) for w in e] + [2]; tout[i, :len(ids)] = ids; tm[i, :len(ids)] = 1
    tin = np.concatenate([np.zeros((B, 1), int), tout[:, :-1]], 1); return src, sm.astype(np.float32), tin, tout, tm.astype(np.float32)
def bleu(refs, hyps):
    cl = rl = 0; m = [0] * 4; t = [0] * 4
    for r, h in zip(refs, hyps):
        cl += len(h); rl += len(r)
        for n in range(1, 5):
            hc = collections.Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1)); rc = collections.Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            m[n - 1] += sum(min(c, rc[g]) for g, c in hc.items()); t[n - 1] += max(len(h) - n + 1, 0)
    if min(m) == 0 or cl == 0: return 0.0
    return 100 * min(1, math.exp(1 - rl / cl)) * math.exp(sum(math.log(m[i] / t[i]) for i in range(4)) / 4)
def translate(p, pairs):
    hyps = []
    for i in range(0, len(pairs), 128):
        src, sm, *_ = batch(pairs[i:i + 128]); out = greedy(p, src, sm, 2)
        for row in out: w = []; [w.append(vocab["tgt"][j]) for j in row if j not in (0, 2)] if False else None; hyps.append(decode_row(row))
    return hyps
def decode_row(row):
    w = []
    for j in row:
        if j == 2 or j == 0: break
        w.append(vocab["tgt"][j])
    return w
p = init(len(vocab["src"]), len(vocab["tgt"]), a.E, a.H, a.H // 2, a.E // 2, seed=0)
acc = {k: np.zeros_like(v) for k, v in p.items()}; accd = {k: np.zeros_like(v) for k, v in p.items()}; rho, eps, clip = 0.95, 1e-6, 5.0
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="15_gru", name="gru-nmt" + ("-smoke" if a.smoke else ""),
                                   config=dict(H=a.H, E=a.E, bs=a.bs, epochs=a.epochs, params=sum(v.size for v in p.values())))
rng = np.random.default_rng(0); hist = []; step = 0
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(train)); te = time.time(); Ls = []; toks = 0
    for i in range(0, len(perm) - a.bs + 1, a.bs):
        pairs = [train[j] for j in perm[i:i + a.bs]]; src, sm, tin, tout, tm = batch(pairs)
        L, G = loss_grads(p, src, sm, tin, tout, tm); gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
        s = min(1.0, clip / (gn + 1e-9))
        for k in p:
            g = G[k] * s; acc[k] = rho * acc[k] + (1 - rho) * g * g
            d = -np.sqrt(accd[k] + eps) / np.sqrt(acc[k] + eps) * g; accd[k] = rho * accd[k] + (1 - rho) * d * d; p[k] += d
        Ls.append(L); toks += tm.sum(); step += 1
        if run and step % 20 == 0: run.log(dict(loss=L, ppl=math.exp(min(L, 20)), grad_norm=gn, clip_scale=s, tokens_per_s=toks / (time.time() - te), upd_over_w=float(np.mean([np.abs(accd[k]).mean() for k in p]))), step=step)
        if (time.time() - t0) / 60 > a.deadline: break
    hyps = translate(p, val); b = bleu([e for _, e in val], hyps); row = dict(epoch=ep, train_loss=float(np.mean(Ls)), val_bleu=b, secs=time.time() - te, mean_hyp_len=float(np.mean([len(h) for h in hyps])),
                                                                       wnorm=float(math.sqrt(sum((v ** 2).sum() for v in p.values()))))
    hist.append(row); print(json.dumps(row), flush=True)
    if run: run.log({**{k: v for k, v in row.items() if k != "epoch"}, "epoch": ep}, step=step)
    if (time.time() - t0) / 60 > a.deadline: print("deadline hit", flush=True); break
ex = [dict(src=" ".join(d), ref=" ".join(e), hyp=" ".join(h)) for (d, e), h in zip(val[:20], hyps[:20])]
json.dump(dict(hist=hist, examples=ex), open(f"{a.out}/train{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
np.savez(f"{a.out}/params{'_smoke' if a.smoke else ''}.npz", **p)
if run: run.finish()
