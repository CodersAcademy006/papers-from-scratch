"""Train one arm (task x head) and evaluate length generalisation.
usage: python train.py --task hull --mode ptr [--steps N] [--smoke] [--deadline MIN] [--tag T]
Heads: ptr (the paper) | att (LSTM+attention, fixed vocab) | plain (LSTM seq2seq, fixed vocab). Fixed vocab size = train n_max + 1."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import ptrnet, tasks

CFG = {  # train n range, eval ns (in-distribution first, then longer than anything seen in training)
    "hull": dict(nmin=5, nmax=15, eval=[5, 10, 15, 20, 30, 40, 50]),
    "sort": dict(nmin=5, nmax=12, eval=[5, 8, 12, 16, 24, 32]),
    "tsp": dict(nmin=5, nmax=8, eval=[5, 6, 7, 8, 9, 10]),
}
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="hull"); ap.add_argument("--mode", default="ptr"); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--E", type=int, default=64); ap.add_argument("--H", type=int, default=128); ap.add_argument("--A", type=int, default=64)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--eval_n", type=int, default=200, help="instances per eval length")
ap.add_argument("--log_every", type=int, default=25); ap.add_argument("--deadline", type=float, default=1e9, help="minutes for this run, checked every step")
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--tag", default="local"); ap.add_argument("--out", default="logs"); ap.add_argument("--wandb", action="store_true")
a = ap.parse_args()
if a.smoke: a.steps, a.eval_every, a.eval_n, a.log_every = 30, 15, 16, 5
c = CFG[a.task]; V = c["nmax"] + 1; name = f"{a.tag}_{a.task}_{a.mode}_s{a.seed}"; t0 = time.time()
rng = np.random.default_rng(a.seed); erng = np.random.default_rng(10_000)  # eval instances are the same for every arm and seed
p = ptrnet.init(a.mode, V=V, E=a.E, H=a.H, A=a.A, seed=a.seed); m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = {k: np.zeros_like(v) for k, v in p.items()}
EVAL = {n: tasks.make_batch(a.task, n, a.eval_n, erng) for n in c["eval"]}  # fixed, generated once
run = None
if a.wandb:
    import wandb
    run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="41_pointer_networks", name=name, config=vars(a), reinit=True)

def evaluate():
    out = {}
    for n, (X, tg, tm, pts) in EVAL.items():
        pred = np.concatenate([ptrnet.greedy(p, a.mode, X[i:i + 100], n + 1) for i in range(0, len(X), 100)]); out[n] = tasks.score(a.task, pred, tg, tm, pts)
    return out

log, evals, wb_keys, grp = [], [], set(), lambda k: "enc" if k.endswith("_e") or k in ("We", "be") else ("att" if k in ("Wa", "Ua", "va") else "dec")
tokseen = 0; tstart = time.time(); hit_deadline = False
for step in range(1, a.steps + 1):
    if (time.time() - t0) / 60 > a.deadline: hit_deadline = True; print("deadline hit at step", step, flush=True); break
    td = time.time(); n = int(rng.integers(c["nmin"], c["nmax"] + 1)); X, tg, tm, _ = tasks.make_batch(a.task, n, a.bs, rng); td = time.time() - td
    lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (step - 1) / a.steps)))  # cosine to 10 percent
    ts = time.time(); L, G, dg = ptrnet.loss_grads(p, a.mode, X, tg, tm); ts = time.time() - ts
    if not np.isfinite(L): print("non-finite loss, stopping", flush=True); break
    gn = {g: float(np.sqrt(sum((G[k] ** 2).sum() for k in G if grp(k) == g))) for g in ("enc", "dec", "att")}; tot = float(np.sqrt(sum(v * v for v in gn.values())))
    sc = min(1.0, 2.0 / (tot + 1e-9)); wn0 = np.sqrt(sum((v ** 2).sum() for v in p.values()))  # clip global norm at 2 (the paper clips at 2)
    for k in p:  # Adam
        g = G[k] * sc; m[k] = 0.9 * m[k] + 0.1 * g; v2[k] = 0.999 * v2[k] + 0.001 * g * g
        upd = lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8); p[k] -= upd
    tokseen += float(tm.sum())
    if step % a.log_every == 0 or step == 1:
        wn = float(np.sqrt(sum((v ** 2).sum() for v in p.values())))
        row = dict(step=step, loss=float(L), tok_acc=float(dg["tok_acc"]), att_entropy=float(dg["att_entropy"]), grad_norm=tot, grad_norm_enc=gn["enc"], grad_norm_dec=gn["dec"],
                   grad_norm_att=gn["att"], clip_scale=float(sc), weight_norm=wn, update_ratio=float(abs(wn - wn0) / wn0), lr=float(lr), n=n, T=int(tg.shape[1]),
                   steps_per_s=step / (time.time() - tstart), tokens_per_s=tokseen / (time.time() - tstart), ms_data=1e3 * td, ms_step=1e3 * ts, elapsed_min=(time.time() - t0) / 60)
        log.append(row); wb_keys |= set(row)
        if run: run.log(row, step=step)
        if step % (a.log_every * 8) == 0 or step == 1: print(f"{name} step {step} loss {L:.4f} tokacc {dg['tok_acc']:.3f} gn {tot:.2f} {row['steps_per_s']:.1f} st/s", flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        te = time.time(); ev = evaluate(); evals.append(dict(step=step, res=ev)); inn = [ev[n] for n in c["eval"] if n <= c["nmax"]]; out = [ev[n] for n in c["eval"] if n > c["nmax"]]
        row = {"eval_exact_in": float(np.mean([r["exact"] for r in inn])), "eval_tok_in": float(np.mean([r["tok"] for r in inn])), "eval_exact_out": float(np.mean([r["exact"] for r in out])),
               "eval_tok_out": float(np.mean([r["tok"] for r in out])), "eval_valid_out": float(np.mean([r["valid"] for r in out])), "eval_seconds": time.time() - te}
        for n in c["eval"]: row[f"exact_n{n}"] = ev[n]["exact"]
        wb_keys |= set(row); print(name, "EVAL", step, {k: round(v, 3) for k, v in row.items() if k.startswith("eval_") and k != "eval_seconds"}, flush=True)
        if run:
            import wandb
            run.log({**row, **{k + "_hist": wandb.Histogram(p[k].ravel()) for k in ("Wh_d",)}}, step=step); wb_keys |= {"Wh_d_hist"}
final = evals[-1]["res"] if evals else evaluate()
res = dict(name=name, args=vars(a), V=V, cfg=c, final={str(k): v for k, v in final.items()}, curve=log, evals=evals, wandb_keys=sorted(wb_keys), n_wandb_keys=len(wb_keys),
           minutes=(time.time() - t0) / 60, hit_deadline=hit_deadline, params=int(sum(v.size for v in p.values())))
Path(a.out).mkdir(exist_ok=True); np.savez(f"{a.out}/{name}-params.npz", **p); json.dump(res, open(f"{a.out}/{name}.json", "w"))
if run: run.finish()
print(name, "DONE", f"{res['minutes']:.1f} min, {res['params']} params, {len(wb_keys)} wandb keys")
