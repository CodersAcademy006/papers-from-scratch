"""Pre-train the numpy BERT (MLM 15% 80/10/10 + NSP) on WikiText-2. AdamW (wd 0.01 on matrices), linear warmup then linear decay, grad clip 1.0.
usage: python train.py --name main [--no-nsp] [--steps N] [--deadline MIN] [--smoke] [--wandb]"""
import sys, os, json, time, math, argparse, signal, resource, warnings, numpy as np
import bert as Bm, data as D
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate sgemm raises spurious FP flags on float32; finiteness is asserted per step below
ap = argparse.ArgumentParser(); ap.add_argument("--name", default="main"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--deadline", type=float, default=120, help="minutes for the whole script"); ap.add_argument("--out", default="logs"); ap.add_argument("--cache", default="data")
ap.add_argument("--d", type=int, default=128); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--ff", type=int, default=512); ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--maxlen", type=int, default=64); ap.add_argument("--vocab", type=int, default=8000); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=7e-4); ap.add_argument("--warmup", type=int, default=250); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--no-nsp", action="store_true"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--eval-every", type=int, default=250); ap.add_argument("--val-n", type=int, default=1000); a = ap.parse_args(); t0 = time.time()
if a.smoke: a.steps = min(a.steps, 40); a.warmup = 10; a.eval_every = 20; a.val_n = 128
os.makedirs(a.out, exist_ok=True); nsp = not a.no_nsp
class Stage:  # hard per-stage timeout so a stuck stage ends the run instead of eating the box
    def __init__(s, name, secs): s.name, s.secs = name, int(secs)
    def __enter__(s): signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError(f"stage {s.name} > {s.secs}s"))); signal.alarm(s.secs)
    def __exit__(s, *e): signal.alarm(0)
with Stage("data", 900): C = D.Corpus(a.cache, a.vocab); vb = D.val_batches(C, a.val_n, 128, a.maxlen)
print("data", json.dumps(C.stats), flush=True)
cfg = dict(d=a.d, h=a.heads, L=a.layers, drop=a.drop)
P = Bm.init(C.V, a.d, a.heads, a.ff, a.layers, a.maxlen, seed=a.seed); nparam = sum(v.size for v in P.values())
m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}; b1, b2, aeps = 0.9, 0.999, 1e-6
budget = (a.deadline - 6) * 60 - (time.time() - t0)  # seconds the training loop may use; the LR schedule finishes at whichever comes first: `steps` or this budget
def frac(s): return max(s / a.steps, (time.time() - tstart) / budget)  # progress 0..1 of the run
lr_at = lambda s: a.lr * (s / a.warmup if s < a.warmup else max(0.0, (1 - frac(s)) / max(1e-9, 1 - a.warmup / a.steps)))
ent = lambda p: float(-(p * np.log(p + 1e-12)).sum(-1).mean())
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity=os.environ.get("WANDB_ENTITY", "srjnupadhyay-pune-university"), group="19_bert", name=a.name + ("-smoke" if a.smoke else ""), config={**vars(a), "params": nparam, **C.stats})
def evaluate(P):
    nll = n = 0; hit = np.zeros(3); cnt = np.zeros(3); nh = nn = 0
    for b in vb:
        _, mlm, _, _, aux = Bm.loss_grads(P, cfg, b, None, False, nsp); k = len(b["ml"]); nll += mlm * k; n += k; ok = aux["mlm_pred"] == b["ml"]
        for t in range(3): hit[t] += ok[b["kind"] == t].sum(); cnt[t] += (b["kind"] == t).sum()
        nh += (aux["nsp_pred"] == b["nl"]).sum(); nn += len(b["nl"])
    return dict(val_mlm_loss=nll / n, val_mlm_ppl=math.exp(nll / n), val_mlm_acc=float(hit.sum() / cnt.sum()), val_acc_mask=float(hit[0] / max(1, cnt[0])), val_acc_random=float(hit[1] / max(1, cnt[1])),
                val_acc_keep=float(hit[2] / max(1, cnt[2])), val_nsp_acc=float(nh / nn))
# baselines on the same val masked positions: unigram (train frequencies) predictor
ml_all = np.concatenate([b["ml"] for b in vb]); uni_ppl = math.exp(float(-np.log(C.unigram[ml_all] + 1e-12).mean())); uni_acc = float((ml_all == C.unigram.argmax()).mean())
print(f"{a.name}: {nparam/1e6:.2f}M params, nsp={nsp}, steps {a.steps}, unigram baseline val ppl {uni_ppl:.0f} acc {uni_acc:.3f}", flush=True)
rng = np.random.default_rng(a.seed); drng = np.random.default_rng(a.seed + 1); hist = []; thist = []; step = 0; tl = []; tt = tstart = time.time(); toks = 0; stop = False
try:
    with Stage("train", max(60, a.deadline * 60 - (time.time() - t0) - 240)):  # hard stop if the loop overruns
        while frac(step) < 1:
            ts = time.time(); bt = D.train_batch(C, rng, a.bs, a.maxlen)
            L, mlm, ns, G, aux = Bm.loss_grads(P, cfg, bt, drng, True, nsp); step += 1; lr = lr_at(step)
            gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values())); sc = min(1.0, 1.0 / (gn + 1e-12)); un = 0.0
            for k in P:
                g = G[k] * sc; m[k] = b1 * m[k] + (1 - b1) * g; v2[k] = b2 * v2[k] + (1 - b2) * g * g
                upd = lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v2[k] / (1 - b2 ** step)) + aeps)
                if P[k].ndim == 2: upd = upd + lr * a.wd * P[k]  # decoupled weight decay, matrices only (not biases/LayerNorm)
                P[k] -= upd; un += float((upd ** 2).sum())
            assert math.isfinite(L) and math.isfinite(gn), f"non-finite at step {step}"
            macc = float((aux["mlm_pred"] == bt["ml"]).mean()); nacc = float((aux["nsp_pred"] == bt["nl"]).mean()); toks += float(bt["am"].sum()); tl.append((L, mlm, ns, macc, nacc))
            if step % 10 == 0:
                wn = math.sqrt(sum(float((v ** 2).sum()) for v in P.values())); ec = aux["ce"][4][-1][0][4]; row = np.mean(tl[-10:], 0)
                rec = dict(step=step, loss=row[0], mlm_loss=row[1], nsp_loss=row[2], mlm_acc=row[3], nsp_acc=row[4], lr=lr, grad_norm=gn, update_norm=math.sqrt(un), update_over_w=math.sqrt(un) / wn, weight_norm=wn,
                           logit_std=aux["logit_std"], cls_norm=aux["cls_norm"], gelu_active_frac=aux["gelu_active"], attn_entropy_last=ent(ec), tokens_per_s=toks / (time.time() - tt), step_time=time.time() - ts,
                           rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, tok_emb_gnorm=float(np.linalg.norm(G["tok"])), masked_per_seq=len(bt["ml"]) / a.bs, seq_len=bt["ids"].shape[1])
                thist.append({k: float(v) for k, v in rec.items()})
                if run: run.log(rec, step=step)
                if step % 50 == 0: print(f"step {step} loss {row[0]:.3f} mlm {row[1]:.3f} nsp {row[2]:.3f} macc {row[3]:.3f} nacc {row[4]:.3f} lr {lr:.2e} gn {gn:.2f} {toks/(time.time()-tt):.0f} tok/s", flush=True)
            if step % a.eval_every == 0:
                with Stage("eval", 300): ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(P))
                hist.append(ev); print("EVAL", json.dumps(ev), flush=True)
                if run: run.log(ev, step=step)
except TimeoutError as e: print(e, flush=True); stop = True
if not hist or hist[-1]["step"] != step:
    with Stage("eval", 300): ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(P)); hist.append(ev); print("EVAL", json.dumps(ev), flush=True)
fin = hist[-1]
stop = stop or step < a.steps; res = dict(name=a.name, nsp=nsp, steps_done=step, steps_planned=a.steps, stopped_early=stop, params=nparam, minutes=(time.time() - t0) / 60, unigram_val_ppl=uni_ppl, unigram_val_acc=uni_acc, cfg=cfg, args=vars(a), data=C.stats, **{"final_" + k: v for k, v in fin.items() if k != "step"})
# qualitative: top-1 predictions on masked positions of the first val examples, plus last-layer attention of example 0
b = vb[0]; _, _, _, _, aux = Bm.loss_grads(P, cfg, b, None, False, nsp); ex = []
for i in range(6):
    toks_ = [C.itos[t] for t in b["ids"][i][b["am"][i] > 0]]; sel = np.where(b["mb"] == i)[0]
    ex.append(dict(text=" ".join(toks_), nsp_label=int(b["nl"][i]), nsp_pred=int(aux["nsp_pred"][i]), masked=[dict(pos=int(b["mp"][j]), kind=int(b["kind"][j]), truth=C.itos[b["ml"][j]], pred=C.itos[aux["mlm_pred"][j]]) for j in sel]))
print("RESULT", json.dumps(res), flush=True); sfx = a.name + ("_smoke" if a.smoke else "")
json.dump(dict(result=res, hist=hist, train_hist=thist, examples=ex), open(f"{a.out}/{sfx}.json", "w"), indent=1)
n0 = int(b["am"][0].sum()); np.savez(f"{a.out}/attn_{sfx}.npz", **{f"layer{l}": aux["ce"][4][l][0][4][0][:, :n0, :n0] for l in range(a.layers)}, tokens=np.array([C.itos[t] for t in b["ids"][0][b["am"][0] > 0]]))  # (heads, T, T) per layer, val example 0
np.savez(f"{a.out}/params_{sfx}.npz", **P)  # not committed (gitignored by size); pulled with the Kaggle output
if run: run.summary.update({k: v for k, v in res.items() if isinstance(v, (int, float))}); run.finish()
