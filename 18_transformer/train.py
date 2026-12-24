"""Train the numpy Transformer on the shared Europarl de->en short pairs (paper 15 data). Adam(0.9,0.98,1e-9) + paper warmup schedule, label smoothing 0.1.
usage: python train.py --name base [--heads 4] [--no-pe] [--epochs N] [--deadline MIN] [--smoke] [--wandb]"""
import sys, os, json, time, math, collections, argparse, signal, resource, numpy as np
import transformer as T, warnings
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate sgemm raises spurious FP flags on float32; finiteness is asserted per step below
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="base"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--deadline", type=float, default=22, help="minutes for the training loop"); ap.add_argument("--out", default="logs"); ap.add_argument("--data", default="../15_gru/data")
ap.add_argument("--d", type=int, default=128); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--ff", type=int, default=512); ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--bs", type=int, default=128); ap.add_argument("--warmup", type=int, default=800); ap.add_argument("--lrf", type=float, default=0.5); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--ls", type=float, default=0.1); ap.add_argument("--no-pe", action="store_true"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--eval-every", type=int, default=2); a = ap.parse_args(); t0 = time.time()
class Stage:  # hard per-stage timeout so a stuck stage ends the run instead of eating the box
    def __init__(s, name, secs): s.name, s.secs = name, int(secs)
    def __enter__(s): signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError(f"stage {s.name} > {s.secs}s"))); signal.alarm(s.secs)
    def __exit__(s, *e): signal.alarm(0)
vocab = json.load(open(f"{a.data}/vocab.json")); si = {w: i for i, w in enumerate(vocab["src"])}; ti = {w: i for i, w in enumerate(vocab["tgt"])}
def load(n, lim=None):
    rows = [l.rstrip("\n").split("\t") for l in open(f"{a.data}/{n}.tsv", encoding="utf8")][:lim]; return [(d.split(), e.split()) for d, e in rows]
def batch(pairs):
    B = len(pairs); Ts = max(len(d) for d, _ in pairs); Tt = max(len(e) for _, e in pairs) + 1
    src = np.zeros((B, Ts), int); sm = np.zeros((B, Ts), np.float32); tout = np.zeros((B, Tt), int); tm = np.zeros((B, Tt), np.float32)
    for i, (d, e) in enumerate(pairs):
        src[i, :len(d)] = [si.get(w, 3) for w in d]; sm[i, :len(d)] = 1
        ids = [ti.get(w, 3) for w in e] + [2]; tout[i, :len(ids)] = ids; tm[i, :len(ids)] = 1
    tin = np.concatenate([np.ones((B, 1), int), tout[:, :-1]], 1); return src, sm, tin, tout, tm  # decoder starts with <s> (id 1)
def bleu(refs, hyps):  # corpus BLEU-4, identical to 15_gru/train.py
    cl = rl = 0; m = [0] * 4; t = [0] * 4
    for r, h in zip(refs, hyps):
        cl += len(h); rl += len(r)
        for n in range(1, 5):
            hc = collections.Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1)); rc = collections.Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            m[n - 1] += sum(min(c, rc[g]) for g, c in hc.items()); t[n - 1] += max(len(h) - n + 1, 0)
    if min(m) == 0 or cl == 0: return 0.0
    return 100 * min(1, math.exp(1 - rl / cl)) * math.exp(sum(math.log(m[i] / t[i]) for i in range(4)) / 4)
def dec_row(row):
    w = []
    for j in row:
        if j in (0, 2): break
        w.append(vocab["tgt"][j])
    return w
def translate(P, pairs):
    hyps = []
    for i in range(0, len(pairs), 250):
        src, sm, *_ = batch(pairs[i:i + 250]); hyps += [dec_row(r) for r in T.greedy(P, cfg, src, sm)]
    return hyps
def val_nll(P, pairs):
    s = n = 0
    for i in range(0, len(pairs), 250):
        src, sm, tin, tout, tm = batch(pairs[i:i + 250]); _, nll, _, _ = T.loss_grads(P, cfg, src, sm, tin, tout, tm, None, False, a.ls); s += nll * float(tm.sum()); n += float(tm.sum())
    return s / n
def attn_stats(aux):  # mean attention entropy (nats) of last enc self-attn and last dec cross-attn
    ent = lambda p: float(-(p * np.log(p + 1e-12)).sum(-1).mean())
    return ent(aux["ce"][1][-1][0][5]), ent(aux["cd"][1][-1][3][5])
cfg = dict(d=a.d, h=a.heads, L=a.layers, pe=not a.no_pe, drop=a.drop)
lim = 512 if a.smoke else None; train = load("train", lim); val = load("val", 128 if a.smoke else 500); test = load("test", 128 if a.smoke else None)
P = T.init(len(vocab["src"]), len(vocab["tgt"]), a.d, a.heads, a.ff, a.layers, seed=a.seed); nparam = sum(v.size for v in P.values())
m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}; b1, b2, aeps = 0.9, 0.98, 1e-9
lr_at = lambda s: a.lrf * a.d ** -.5 * min(s ** -.5, s * a.warmup ** -1.5)  # paper Eq. 3
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="18_transformer", name=a.name + ("-smoke" if a.smoke else ""), config={**vars(a), "params": nparam})
print(f"{a.name}: {nparam/1e6:.2f}M params, {len(train)} train pairs, cfg {cfg}", flush=True)
rng = np.random.default_rng(a.seed); drng = np.random.default_rng(a.seed + 1); hist = []; step = 0; stop = False; best = (-1, None)
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(train)); te = time.time(); Ls = []; Ns = []; toks = 0
    try:
        with Stage("train_epoch", 15 * 60):
            for i in range(0, len(perm) - a.bs + 1, a.bs):
                ts = time.time(); src, sm, tin, tout, tm = batch([train[j] for j in perm[i:i + a.bs]])
                L, nll, G, aux = T.loss_grads(P, cfg, src, sm, tin, tout, tm, drng, True, a.ls); step += 1; lr = lr_at(step)
                gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values())); un = 0.0
                for k in P:
                    m[k] = b1 * m[k] + (1 - b1) * G[k]; v2[k] = b2 * v2[k] + (1 - b2) * G[k] ** 2
                    upd = lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v2[k] / (1 - b2 ** step)) + aeps); P[k] -= upd; un += float((upd ** 2).sum())
                assert math.isfinite(L) and math.isfinite(gn), f"non-finite at step {step}"; Ls.append(L); Ns.append(nll); toks += float(tm.sum())
                if run and step % 10 == 0:
                    ee, ec = attn_stats(aux); wn = math.sqrt(sum(float((v ** 2).sum()) for v in P.values()))
                    run.log(dict(loss=L, nll=nll, ppl=math.exp(min(nll, 20)), lr=lr, grad_norm=gn, update_norm=math.sqrt(un), update_over_w=math.sqrt(un) / wn, weight_norm=wn, logit_std=aux["logit_std"],
                                 enc_attn_entropy=ee, cross_attn_entropy=ec, ffn_active_frac=float((aux["cd"][1][-1][6][1] > 0).mean()), tokens_per_s=toks / (time.time() - te),
                                 step_time=time.time() - ts, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, emb_t_gnorm=float(np.linalg.norm(G["emb_t"]))), step=step)
                if (time.time() - t0) / 60 > a.deadline: stop = True; break
    except TimeoutError as e: print(e, flush=True); stop = True
    row = dict(epoch=ep, step=step, train_loss=float(np.mean(Ls)), train_nll=float(np.mean(Ns)), secs=time.time() - te)
    if ep % a.eval_every == 0 or stop or ep == a.epochs:
        with Stage("val", 300):
            hy = translate(P, val); row.update(val_bleu=bleu([e for _, e in val], hy), val_nll=val_nll(P, val), mean_hyp_len=float(np.mean([len(h) for h in hy])))
            row["val_ppl"] = math.exp(row["val_nll"])
        if row["val_bleu"] > best[0]: best = (row["val_bleu"], {k: v.copy() for k, v in P.items()})
    hist.append(row); print(json.dumps(row), flush=True)
    if run: run.log({k: v for k, v in row.items() if k not in ("step",)}, step=step)
    if stop: print("deadline/timeout hit, stopping", flush=True); break
with Stage("test", 600):  # final model, 2000 test pairs, greedy; best-val checkpoint is also reported
    hy = translate(P, test); tb = bleu([e for _, e in test], hy)
    Pb = best[1] or P; Pcur, P = P, Pb; hyb = translate(P, test); tbb = bleu([e for _, e in test], hyb); P = Pcur
res = dict(name=a.name, test_bleu_final=tb, test_bleu_bestval=tbb, best_val_bleu=best[0], n_test=len(test), params=nparam, steps=step, epochs=len(hist), train_minutes=(time.time() - t0) / 60, cfg=cfg, args=vars(a))
print("TEST", json.dumps(res), flush=True)
sfx = a.name + ("_smoke" if a.smoke else ""); ex = [dict(src=" ".join(d), ref=" ".join(e), hyp=" ".join(h)) for (d, e), h in zip(test[:25], hy[:25])]
json.dump(dict(result=res, hist=hist, examples=ex), open(f"{a.out}/{sfx}.json", "w"), indent=1); np.savez(f"{a.out}/params_{sfx}.npz", **(best[1] or P))
if run: run.summary.update({k: v for k, v in res.items() if isinstance(v, (int, float))}); run.finish()
