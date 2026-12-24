"""Train the numpy GPT-3 (alternating dense / banded attention) on WikiText-2 (byte-level BPE, V=1024) for a FIXED token budget (steps * bs * ctx), then probe in-context learning.
AdamW (wd 0.1 on matrices), linear warmup then cosine to 10%, grad clip 1.0, dropout 0.1. Size ladder SIZES = (layers, width, heads), d_head 16, d_ff = 4 d (paper Table 2.1 uses d_ff = 4 d_model).
usage: python train.py --size m --attn alt|dense [--seed 0] [--steps N] [--deadline MIN] [--smoke] [--wandb]
Writes logs/NAME.json (result, val history, train history, ctx sweep, per-position loss, ICL probes, samples) with NAME = SIZE_ATTN_sSEED. If the deadline cuts the loop short the run is flagged stopped_early and excluded from fits."""
import sys, os, json, time, math, argparse, signal, resource, warnings, numpy as np
import gpt3 as M, data as D, icl
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate sgemm raises spurious FP flags on float32; finiteness is asserted per step below
ap = argparse.ArgumentParser(); ap.add_argument("--size", default="m"); ap.add_argument("--attn", default="alt", choices=["alt", "dense"]); ap.add_argument("--win", type=int, default=16); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--deadline", type=float, default=120, help="minutes for the whole script"); ap.add_argument("--out", default="logs"); ap.add_argument("--cache", default="data")
ap.add_argument("--ctx", type=int, default=128); ap.add_argument("--merges", type=int, default=768); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=200); ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--icl-reserve", type=float, default=12, help="minutes kept after the loop for final eval + ICL"); ap.add_argument("--eval-every", type=int, default=250); ap.add_argument("--val-windows", type=int, default=128); ap.add_argument("--sweep-tokens", type=int, default=131072)
a = ap.parse_args(); t0 = time.time(); SIZES = dict(xxs=(2, 16, 1), xs=(2, 32, 2), s=(3, 48, 3), m=(4, 64, 4), l=(6, 96, 6)); a.layers, a.d, a.heads = SIZES[a.size]; a.ff = 4 * a.d; a.name = f"{a.size}_{a.attn}_s{a.seed}"
if a.smoke: a.steps = min(a.steps, 40); a.warmup = 10; a.eval_every = 20; a.val_windows = 16; a.sweep_tokens = 4096
os.makedirs(a.out, exist_ok=True)
class Stage:  # hard per-stage timeout so a stuck stage ends the run instead of eating the box
    def __init__(s, name, secs): s.name, s.secs = name, int(secs)
    def __enter__(s): signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError(f"stage {s.name} > {s.secs}s"))); signal.alarm(s.secs)
    def __exit__(s, *e): signal.alarm(0)
with Stage("data", 900): tr, va, merges, vbytes, tbytes = D.prepare(a.cache, a.merges)
V = 256 + len(merges); tk = D.BBPE(merges); T = a.ctx; bpt = vbytes / len(va); stats = dict(V=V, train_tokens=len(tr), val_tokens=len(va), val_bytes=vbytes, bytes_per_token=bpt)
print("data", json.dumps(stats), flush=True)
cfg = dict(d=a.d, h=a.heads, L=a.layers, drop=a.drop, ln="pre", attn=a.attn, win=a.win)
P = M.init(V, a.d, a.heads, a.ff, a.layers, T, seed=a.seed, ); nparam = sum(v.size for v in P.values()); n_ne = sum(v.size for k, v in P.items() if k.startswith("l") and not k.startswith("lnf"))  # non-embedding params, as in Kaplan et al.
m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}; b1, b2, aeps = 0.9, 0.99, 1e-8
budget = (a.deadline - a.icl_reserve) * 60 - (time.time() - t0)  # seconds the training loop may use; the LR schedule finishes at whichever comes first: `steps` or this budget
def frac(s): return max(s / a.steps, (time.time() - tstart) / budget)  # progress 0..1 of the run
lr_at = lambda s: a.lr * (s / a.warmup if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac(s)))))
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity=os.environ.get("WANDB_ENTITY", "srjnupadhyay-pune-university"), group="21_gpt3", name=a.name + ("-smoke" if a.smoke else ""), config={**vars(a), "params": nparam, "params_nonemb": n_ne, **stats})
def windows(tok, c, n=None):  # non-overlapping (len c) input/target windows
    k = (len(tok) - 1) // c; k = k if n is None else min(k, n); return tok[:k * c].reshape(k, c), tok[1:k * c + 1].reshape(k, c)
def nll_windows(P, tok, c, n=None, bs=32):
    x, y = windows(tok, c, n); out = []
    for i in range(0, len(x), bs): out.append(M.loss_grads(P, cfg, x[i:i + bs].astype(np.int64), y[i:i + bs].astype(np.int64), None, False)[2]["nll"])
    return np.concatenate(out)  # (n_windows, c)
def evaluate(P):
    nl = nll_windows(P, va, T, a.val_windows); l = float(nl.mean()); return dict(val_loss=l, val_ppl=math.exp(l), val_bpb=l / bpt / math.log(2))
bf = f"{a.out}/data_stats.json"
b = json.load(open(bf))["stats"] if os.path.exists(bf) else D.lm_baselines(tr, va, V, vbytes)  # pipeline writes the baselines once; recomputed only when train.py runs stand-alone
print(f"{a.name}: {nparam/1e6:.3f}M params ({n_ne/1e6:.3f}M non-embedding), attn={a.attn}, win={a.win}, steps {a.steps}, {a.steps * a.bs * T / 1e6:.2f}M tokens; val baselines unigram ppl {b['unigram_val_ppl']:.1f} bigram ppl {b['bigram_val_ppl']:.1f}", flush=True)
rng = np.random.default_rng(a.seed); drng = np.random.default_rng(a.seed + 1); hist = []; thist = []; step = 0; tl = []; tt = tstart = time.time(); toks = 0; stop = False; diverged = None; ar = np.arange(T)
ent = lambda p: float(-(p * np.log(p + 1e-12)).sum(-1).mean())
gn_of = lambda G, pre: math.sqrt(sum(float((g ** 2).sum()) for k, g in G.items() if k.startswith(pre)))
try:
    with Stage("train", max(60, a.deadline * 60 - (time.time() - t0) - 300)):  # hard stop if the loop overruns
        while frac(step) < 1:
            ts = time.time(); st = rng.integers(0, len(tr) - T - 1, a.bs); ix = st[:, None] + ar[None]; x, y = tr[ix].astype(np.int64), tr[ix + 1].astype(np.int64)
            L, G, aux = M.loss_grads(P, cfg, x, y, drng, True); step += 1; lr = lr_at(step)
            gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
            if not (math.isfinite(L) and math.isfinite(gn)): diverged = step; print(f"DIVERGED at step {step}: loss {L} grad norm {gn}", flush=True); break  # params are still the last finite ones
            sc = min(1.0, 1.0 / (gn + 1e-12)); un = 0.0
            for k in P:
                g = G[k] * sc; m[k] = b1 * m[k] + (1 - b1) * g; v2[k] = b2 * v2[k] + (1 - b2) * g * g
                upd = lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v2[k] / (1 - b2 ** step)) + aeps)
                if P[k].ndim == 2 and k != "pos": upd = upd + lr * a.wd * P[k]  # decoupled weight decay on matrices (not biases / LN / positions)
                P[k] -= upd; un += float((upd ** 2).sum())
            toks += x.size; tl.append((L, aux["nll"][:, :8].mean(), aux["nll"][:, -32:].mean()))
            if step % 10 == 0:
                wn = math.sqrt(sum(float((v ** 2).sum()) for v in P.values())); row = np.mean(tl[-10:], 0)
                rec = dict(step=step, loss=row[0], ppl=math.exp(row[0]), bpb=row[0] / bpt / math.log(2), loss_first8_pos=row[1], loss_last32_pos=row[2], lr=lr, grad_norm=gn, clipped=float(gn > 1.0), update_norm=math.sqrt(un),
                           update_over_w=math.sqrt(un) / wn, weight_norm=wn, logit_std=aux["logit_std"], gelu_active_frac=aux["gelu_active"], attn_entropy_last=ent(aux["attn_last"]), resid_rms_in=aux["resid"][0], resid_rms_out=aux["resid"][-1],
                           grad_norm_block0=gn_of(G, "l0."), grad_norm_blockLast=gn_of(G, f"l{a.layers - 1}."), tok_emb_gnorm=float(np.linalg.norm(G["tok"])), tokens_seen=toks,
                           tokens_per_s=toks / (time.time() - tt), step_time=time.time() - ts, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
                thist.append({k: float(v) for k, v in rec.items()})
                if run: run.log(rec, step=step)
                if step % 50 == 0: print(f"step {step} loss {row[0]:.3f} ppl {math.exp(row[0]):.1f} lr {lr:.2e} gn {gn:.2f} resid {aux['resid'][0]:.2f}->{aux['resid'][-1]:.2f} {toks/(time.time()-tt):.0f} tok/s", flush=True)
            if step % a.eval_every == 0:
                with Stage("eval", 300): ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(P))
                hist.append(ev); print("EVAL", json.dumps(ev), flush=True)
                if run: run.log(ev, step=step)
except TimeoutError as e: print(e, flush=True); stop = True
if not hist or hist[-1]["step"] != step:  # also covers a diverged run: last finite params are evaluated
    with Stage("eval", 300): ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(P)); hist.append(ev); print("EVAL", json.dumps(ev), flush=True)
fin = hist[-1]
with Stage("final", 900):  # perplexity vs context length: non-overlapping windows of c tokens over the same val prefix; token t sees at most c-1 earlier tokens
    sweep = []; pos_curve = None
    for c in [c for c in (1, 4, 16, 64, 128) if c <= T]:
        nl = nll_windows(P, va[:a.sweep_tokens + 1], c); l = float(nl.mean()); sweep.append(dict(ctx=c, val_loss=l, val_ppl=math.exp(l), val_bpb=l / bpt / math.log(2), n_tokens=int(nl.size)))
        if c == T: pos_curve = nl.mean(0).tolist()
    nlf = nll_windows(P, va, T); full = dict(val_loss=float(nlf.mean()), val_ppl=math.exp(float(nlf.mean())), val_bpb=float(nlf.mean()) / bpt / math.log(2), n_tokens=int(nlf.size))
print("SWEEP", json.dumps(sweep), flush=True)
stop = stop or step < a.steps; res = dict(name=a.name, size=a.size, attn=a.attn, seed=a.seed, params_nonemb=n_ne, steps_done=step, steps_planned=a.steps, stopped_early=stop, diverged_at=diverged, params=nparam, minutes=(time.time() - t0) / 60,
           tokens_seen=toks, epochs=toks / len(tr), baselines=b, cfg=cfg, args=vars(a), data=stats, final_full_val=full, **{"final_" + k: v for k, v in fin.items() if k != "step"})
with Stage("samples", 300):  # qualitative: continue 3 val prompts (48 tokens) for 100 tokens, top-k 40 (paper's setting), the last at temperature 0.7; fixed seeds
    srng = np.random.default_rng(7); samples = []
    for i, (s0, temp) in enumerate([(1000, 1.0), (50000, 1.0), (120000, 0.7)]):
        pr = va[s0:s0 + 48].tolist(); ids = M.generate(P, cfg, pr, 100, srng, temp=temp, topk=40, maxlen=T); samples.append(dict(temp=temp, prompt=tk.decode(ids[:48]), continuation=tk.decode(ids[48:])))
with Stage("icl", 300 if a.smoke else 1500): res["icl"] = icl.run_icl(P, cfg, va, tk, V, a.cache, a.smoke)  # in-context probes, see icl.py
print("ICL", json.dumps(res["icl"]), flush=True)
sfx = a.name + ("_smoke" if a.smoke else "")
open(f"{a.out}/samples_{sfx}.txt", "w").write("".join(f"--- sample {i} (temp {s['temp']}, top-k 40)\nPROMPT: {s['prompt']}\nCONTINUATION: {s['continuation']}\n\n" for i, s in enumerate(samples)))
print("RESULT", json.dumps(res), flush=True)
json.dump(dict(result=res, hist=hist, train_hist=thist, ctx_sweep=sweep, pos_curve=pos_curve, samples=samples), open(f"{a.out}/{sfx}.json", "w"), indent=1)
np.savez(f"{a.out}/params_{sfx}.npz", **P)  # not committed (large); pulled with the Kaggle output
if run: run.summary.update({k: v for k, v in {**res, **res["icl"]}.items() if isinstance(v, (int, float))}); run.finish()
