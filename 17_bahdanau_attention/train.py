"""Train RNNsearch (paper 17) on the shared Europarl de->en corpus from 15_gru. Same optimiser/budget as the 15 baseline: Adadelta rho .95, clip 5, batch 64.
usage: python train.py [--smoke] [--epochs N] [--deadline MIN] [--out DIR] [--wandb]"""
import sys, json, time, math, collections, argparse, warnings, numpy as np
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # spurious on macOS Accelerate + numpy 2.x, results are finite
from attn_nmt import init, loss_grads, greedy
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--deadline", type=float, default=24); ap.add_argument("--out", default="logs"); ap.add_argument("--data", default="../15_gru/data")
ap.add_argument("--He", type=int, default=128); ap.add_argument("--Hd", type=int, default=256); ap.add_argument("--E", type=int, default=128)
ap.add_argument("--A", type=int, default=128); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--init", default=None, help="continue from this params.npz (fresh Adadelta state)"); ap.add_argument("--ep0", type=int, default=0, help="epochs already done")
ap.add_argument("--tag", default="")
ap.add_argument("--stage_timeout", type=float, default=120, help="max seconds for one val pass")
a = ap.parse_args() if __name__ == "__main__" else ap.parse_args([]); t0 = time.time()
vocab = json.load(open(f"{a.data}/vocab.json")); si = {w: i for i, w in enumerate(vocab["src"])}; ti = {w: i for i, w in enumerate(vocab["tgt"])}
def load(n, lim=None):
    rows = [l.rstrip("\n").split("\t") for l in open(f"{a.data}/{n}.tsv", encoding="utf8")][:lim]; return [(d.split(), e.split()) for d, e in rows]
def batch(pairs):
    B = len(pairs); Ts = max(len(d) for d, _ in pairs); Tt = max(len(e) for _, e in pairs) + 1
    src = np.zeros((B, Ts), int); sm = np.zeros((B, Ts)); tout = np.zeros((B, Tt), int); tm = np.zeros((B, Tt))
    for i, (d, e) in enumerate(pairs):
        src[i, :len(d)] = [si.get(w, 3) for w in d]; sm[i, :len(d)] = 1
        ids = [ti.get(w, 3) for w in e] + [2]; tout[i, :len(ids)] = ids; tm[i, :len(ids)] = 1
    tin = np.concatenate([np.zeros((B, 1), int), tout[:, :-1]], 1); return src, sm.astype(np.float32), tin, tout, tm.astype(np.float32)
def bleu(refs, hyps):  # same corpus BLEU-4 as 15_gru/train.py
    cl = rl = 0; m = [0] * 4; t = [0] * 4
    for r, h in zip(refs, hyps):
        cl += len(h); rl += len(r)
        for n in range(1, 5):
            hc = collections.Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1)); rc = collections.Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            m[n - 1] += sum(min(c, rc[g]) for g, c in hc.items()); t[n - 1] += max(len(h) - n + 1, 0)
    if min(m) == 0 or cl == 0: return 0.0
    return 100 * min(1, math.exp(1 - rl / cl)) * math.exp(sum(math.log(m[i] / t[i]) for i in range(4)) / 4)
def decode_row(row):
    w = []
    for j in row:
        if j == 2 or j == 0: break
        w.append(vocab["tgt"][j])
    return w
def translate(p, pairs, want_att=False):
    hyps, atts = [], []
    for i in range(0, len(pairs), 128):
        src, sm, *_ = batch(pairs[i:i + 128]); out, al = greedy(p, src, sm, 2)
        for k, row in enumerate(out):
            hyps.append(decode_row(row)); atts.append(al[k, :len(hyps[-1]) + 1, :int(sm[k].sum())])
    return (hyps, atts) if want_att else hyps
def val_loss(p, pairs):
    L = n = 0
    for i in range(0, len(pairs), 128):
        src, sm, tin, tout, tm = batch(pairs[i:i + 128]); l, _ = loss_grads(p, src, sm, tin, tout, tm, False); L += l * tm.sum(); n += tm.sum()
    return L / n
def att_stats(atts):  # entropy (nats), peak weight, share of mass on the diagonal-ish source position
    ent = [-(al * np.log(al + 1e-12)).sum(1).mean() for al in atts]; pk = [al.max(1).mean() for al in atts]
    return float(np.mean(ent)), float(np.mean(pk))
if __name__ == "__main__":
    train, val = load("train", 256 if a.smoke else None), load("val", 128 if a.smoke else 500)
    p = init(len(vocab["src"]), len(vocab["tgt"]), a.E, a.He, a.Hd, a.A, a.Hd // 2, a.E // 2, seed=0)
    if a.init: p = {k: v for k, v in np.load(a.init).items()}
    acc = {k: np.zeros_like(v) for k, v in p.items()}; accd = {k: np.zeros_like(v) for k, v in p.items()}; rho, eps, clip = 0.95, 1e-6, 5.0
    grp = lambda k: "att" if k in ("Wa", "Ua", "va") else "enc" if k[1:2] in "fb" and k[0] in "WU" or k == "Es" else "out" if k in ("Uo", "Vo", "Co", "Gr", "Gl") else "dec"
    run = None
    if a.wandb:
        import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="17_bahdanau_attention",
                                       name="rnnsearch" + ("-smoke" if a.smoke else "") + a.tag, mode="offline", dir=a.out,
                                       config=dict(He=a.He, Hd=a.Hd, E=a.E, A=a.A, bs=a.bs, epochs=a.epochs, params=sum(v.size for v in p.values())))
    rng = np.random.default_rng(0); hist = []; step = 0; best = -1
    for ep in range(a.ep0 + 1, a.epochs + 1):
        perm = rng.permutation(len(train)); te = time.time(); Ls = []; toks = 0; gns = []
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            pairs = [train[j] for j in perm[i:i + a.bs]]; src, sm, tin, tout, tm = batch(pairs)
            L, G = loss_grads(p, src, sm, tin, tout, tm); gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
            s = min(1.0, clip / (gn + 1e-9)); gg = collections.defaultdict(float)
            for k in p:
                g = G[k] * s; gg[grp(k)] += float((G[k] ** 2).sum()); acc[k] = rho * acc[k] + (1 - rho) * g * g
                d = -np.sqrt(accd[k] + eps) / np.sqrt(acc[k] + eps) * g; accd[k] = rho * accd[k] + (1 - rho) * d * d; p[k] += d
            Ls.append(L); gns.append(gn); toks += tm.sum(); step += 1
            if run and step % 20 == 0:
                run.log(dict(loss=L, ppl=math.exp(min(L, 20)), grad_norm=gn, clip_scale=s, tokens_per_s=toks / (time.time() - te),
                             upd_over_w=float(np.mean([np.abs(accd[k]).mean() for k in p])), **{f"gnorm_{n}": math.sqrt(v) for n, v in gg.items()}), step=step)
            if (time.time() - t0) / 60 > a.deadline: break
        tv = time.time(); hyps, atts = translate(p, val, True); b = bleu([e for _, e in val], hyps); vl = val_loss(p, val)
        if time.time() - tv > a.stage_timeout: print("val pass exceeded stage timeout", flush=True)
        ent, pk = att_stats(atts)
        row = dict(epoch=ep, train_loss=float(np.mean(Ls)), val_loss=float(vl), val_bleu=b, secs=time.time() - te, mean_hyp_len=float(np.mean([len(h) for h in hyps])),
                   wnorm=float(math.sqrt(sum((v ** 2).sum() for v in p.values()))), att_entropy=ent, att_peak=pk, grad_norm_mean=float(np.mean(gns)),
                   clip_frac=float(np.mean(np.array(gns) > clip)))
        hist.append(row); print(json.dumps(row), flush=True)
        if run: run.log({**{k: v for k, v in row.items() if k != "epoch"}, "epoch": ep}, step=step)
        if b > best: best = b; np.savez(f"{a.out}/params{'_smoke' if a.smoke else ''}.npz", **p)  # best-val checkpoint
        if (time.time() - t0) / 60 > a.deadline: print("deadline hit", flush=True); break
    ex = [dict(src=" ".join(d), ref=" ".join(e), hyp=" ".join(h)) for (d, e), h in zip(val[:20], hyps[:20])]
    json.dump(dict(hist=hist, examples=ex, best_val_bleu=best), open(f"{a.out}/train{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
    if run:
        run.summary["best_val_bleu"] = best; run.finish()
