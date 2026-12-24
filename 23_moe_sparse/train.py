"""Train the GRU-MoE-GRU LM (paper 23) on the English side of the shared Europarl corpus (15_gru/data tsv, 2nd column), Adam.
usage: python train.py --name moe16 --experts 16 [--balance 0] [--smoke] [--deadline MIN] [--wandb]
experts=1 is the dense baseline (one FFN with k*hid hidden units = same active FFN compute as top-k experts of size hid)."""
import os, sys, json, time, math, argparse, numpy as np
from moe import lm_init, lm_loss
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--experts", type=int, default=16); ap.add_argument("--k", type=int, default=2)
ap.add_argument("--hid", type=int, default=32); ap.add_argument("--d", type=int, default=64); ap.add_argument("--balance", type=float, default=0.1, help="w_importance = w_load")
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--deadline", type=float, default=22, help="minutes, whole run"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="logs"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); t0 = time.time()
over = lambda: (time.time() - t0) / 60 > a.deadline
vocab = json.load(open(f"{a.data}/vocab.json"))["tgt"]; wi = {w: i for i, w in enumerate(vocab)}; V = len(vocab)  # <pad>0 <s>1 </s>2 <unk>3
def load(n, lim=None):
    return [l.rstrip("\n").split("\t")[1].split() for l in open(f"{a.data}/{n}.tsv", encoding="utf8")][:lim]
def tensors(sents):
    T = max(len(s) for s in sents) + 1; ids = np.zeros((len(sents), T), int); tgt = np.zeros_like(ids); m = np.zeros((len(sents), T))
    for i, s in enumerate(sents):
        t = [wi.get(w, 3) for w in s] + [2]; ids[i, 0] = 1; ids[i, 1:len(t)] = t[:-1]; tgt[i, :len(t)] = t; m[i, :len(t)] = 1
    return ids, tgt, m
lim = 512 if a.smoke else None; train, val, test = load("train", lim), load("val", 256 if a.smoke else None), load("test", 256 if a.smoke else None)
assert time.time() - t0 < 60, "data stage over 60s"
dense = a.experts == 1; hid = a.hid * a.k if dense else a.hid; w = 0.0 if (dense or a.balance == 0) else a.balance
P = lm_init(V, a.d, a.experts, hid, seed=a.seed); nparam = sum(v.size for v in P.values())
moe_p = sum(v.size for k, v in P.items() if k.startswith("m_")); active_moe = P["m_W1"][0].size * 2 * (1 if dense else a.k) + (0 if dense else P["m_Wg"].size * 2)
mo = {k: np.zeros_like(v) for k, v in P.items()}; ve = {k: np.zeros_like(v) for k, v in P.items()}
run = None
if a.wandb:
    import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="23_moe_sparse", name=a.name + ("-smoke" if a.smoke else ""),
                                   config=dict(vars(a), params=nparam, moe_params=moe_p, active_ffn_params=int(active_moe), vocab=V, w_balance=w), settings=wandb.Settings(init_timeout=60))
def evaluate(sents, bs=256):
    es = time.time(); nll = cnt = 0.0; counts = np.zeros(a.experts); imp = np.zeros(a.experts); nl = 0
    for i in range(0, len(sents), bs):
        assert time.time() - es < 180, 'eval stage over 180s'
        ids, tgt, m = tensors(sents[i:i + bs]); _, st, _ = lm_loss(P, ids, tgt, m, a.k, want_grads=False); nll += st["nll_sum"]; cnt += st["cnt"]
        if st["aux"] is not None: imp += st["aux"]["importance"]; counts += st["aux"]["inK"].sum(0)
    cv = lambda v: float(v.std() / v.mean()) if a.experts > 1 else 0.0
    return dict(ppl=math.exp(nll / cnt), loss=nll / cnt, imp_cv=cv(imp), load_cv=cv(counts), util=(counts / max(counts.sum(), 1)).tolist(), imp=(imp / max(imp.sum(), 1)).tolist())
nrng = np.random.default_rng(a.seed + 1); rng = np.random.default_rng(a.seed); hist = []; step = 0; best = (1e9, None); bad = 0; cap = 0.0
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(train)); te = time.time(); Ls = []; toks = 0
    for i in range(0, len(perm) - a.bs + 1, a.bs):
        ts = time.time(); ids, tgt, m = tensors([train[j] for j in perm[i:i + a.bs]])
        L, st, G = lm_loss(P, ids, tgt, m, a.k, nrng, w, w); gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values())); sc = min(1.0, 1.0 / (gn + 1e-9)); step += 1
        for k_ in P:
            g = G[k_] * sc; mo[k_] = 0.9 * mo[k_] + 0.1 * g; ve[k_] = 0.999 * ve[k_] + 0.001 * g * g
            P[k_] -= a.lr * (mo[k_] / (1 - 0.9 ** step)) / (np.sqrt(ve[k_] / (1 - 0.999 ** step)) + 1e-8)
        Ls.append(st["ce"]); toks += st["cnt"]
        if run and step % 10 == 0:
            d = dict(**{"train/ce": st["ce"], "train/ppl": math.exp(min(st["ce"], 20)), "train/imp_loss": st["imp_loss"], "train/load_loss": st["load_loss"], "train/grad_norm": gn,
                        "train/tokens_per_s": toks / (time.time() - te), "train/step_s": time.time() - ts, "train/clip_scale": sc, "train/epoch": ep})
            if st["aux"] is not None:
                from moe import cv2
                d.update({"gate/importance_cv": math.sqrt(max(cv2(st["aux"]["importance"]), 0)), "gate/experts_used": int((st["aux"]["inK"].sum(0) > 0).sum()),
                          "gate/wg_norm": float(np.linalg.norm(P["m_Wg"])), "gate/wn_norm": float(np.linalg.norm(P["m_Wn"])), "gate/max_util": float(st["aux"]["inK"].sum(0).max() / st["aux"]["inK"].sum())})
                if "load" in st["aux"]: d["gate/load_cv_smooth"] = math.sqrt(max(cv2(st["aux"]["load"]), 0))
            run.log(d, step=step)
        if over(): break
    v = evaluate(val); row = dict(epoch=ep, train_ce=float(np.mean(Ls)), val_ppl=v["ppl"], val_imp_cv=v["imp_cv"], val_load_cv=v["load_cv"], secs=time.time() - te, steps=step); hist.append(row); print(row, flush=True)
    if run:
        u = np.array(v["util"]) if a.experts > 1 else np.ones(1); run.log({"val/ppl": v["ppl"], "val/loss": v["loss"], "val/importance_cv": v["imp_cv"], "val/load_cv_hard": v["load_cv"], "val/experts_used": int((u > 0).sum()),
            "val/dead_experts": int((u == 0).sum()), "val/util_entropy": float(-(u[u > 0] * np.log(u[u > 0])).sum()), "val/util_hist": wandb.Histogram(np_histogram=(u, np.arange(len(u) + 1))), "epoch": ep}, step=step)
    if v["ppl"] < best[0]: best = (v["ppl"], {k_: x.copy() for k_, x in P.items()}); bad = 0
    else: bad += 1
    if bad >= a.patience or over(): break
P = best[1] or P; vf = evaluate(val); tf = evaluate(test); ids, tgt, m = tensors(test[:256]); _, st, _ = lm_loss(P, ids, tgt, m, a.k, nrng, w, w, want_grads=False)
res = dict(name=a.name, experts=a.experts, k=a.k, balance=w, params=nparam, moe_params=moe_p, active_ffn_params=int(active_moe), val_ppl=vf["ppl"], test_ppl=tf["ppl"], test_imp_cv=tf["imp_cv"], test_load_cv=tf["load_cv"],
           test_util=tf["util"], test_importance_share=tf["imp"], epochs=len(hist), steps=step, minutes=(time.time() - t0) / 60, hit_deadline=over(), history=hist, smoke=a.smoke)
if st["aux"] is not None and "load" in st["aux"]:
    from moe import cv2; res["test_load_cv_smooth_noisy"] = math.sqrt(max(cv2(st["aux"]["load"]), 0))
os.makedirs(a.out, exist_ok=True); json.dump(res, open(f"{a.out}/{a.name}{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
if run:
    run.summary.update({"test/ppl": tf["ppl"], "test/importance_cv": tf["imp_cv"], "test/load_cv_hard": tf["load_cv"], "test/val_ppl": vf["ppl"]})
    if a.experts > 1: run.log({"test/util_hist": wandb.Histogram(np_histogram=(np.array(tf["util"]), np.arange(a.experts + 1))), "test/util_table": wandb.Table(columns=["expert", "util", "importance"], data=[[i, u, im] for i, (u, im) in enumerate(zip(tf["util"], tf["imp"]))])})
    run.finish()
print(f"{a.name}: val ppl {vf['ppl']:.2f} test ppl {tf['ppl']:.2f} imp_cv {tf['imp_cv']:.3f} load_cv {tf['load_cv']:.3f} params {nparam} mins {(time.time()-t0)/60:.1f}")
