"""Train the scaled-down Tacotron 2 on short LJSpeech utterances (data/lj_short.npz from prep_data.py). Adam, grad clip, prenet dropout 0.5, teacher forcing.
Logs attention-alignment diagnostics (teacher forced and free running) so the emergence of the diagonal can be seen over training.
usage: python train.py [--smoke] [--steps N] [--deadline MIN] [--out DIR] [--tag NAME] [--wandb]"""
import sys, json, time, math, argparse, warnings, os, numpy as np
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # spurious on macOS Accelerate + numpy 2.x
import tacotron2 as T
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--deadline", type=float, default=10); ap.add_argument("--out", default="logs"); ap.add_argument("--data", default="data/lj_short.npz"); ap.add_argument("--tag", default="")
ap.add_argument("--r", type=int, default=2); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr_half", type=float, default=4000, help="lr halves every N steps")
ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--He", type=int, default=64); ap.add_argument("--Hd", type=int, default=128); ap.add_argument("--A", type=int, default=64); ap.add_argument("--wandb", action="store_true")
ap.add_argument("--no_loc", action="store_true", help="ablation: zero the location features (plain additive attention)")
ap.add_argument("--stage_timeout", type=float, default=120, help="max seconds for one eval pass"); a = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
t0 = time.time(); R = a.r; M = 40


def load(path):
    d = np.load(path, allow_pickle=True); cid = {ch: i + 1 for i, ch in enumerate(T.CHARS)}
    return [(np.array([cid[c] for c in t if c in cid]), m) for t, m in zip(d["text"], d["mel"])], list(d["text"])


def make_batch(items, mu, sd):
    B = len(items); Tc = max(len(t) for t, _ in items); Td = max(math.ceil(len(m) / R) for _, m in items); txt = np.zeros((B, Tc), int); cm = np.zeros((B, Tc), np.float32)
    mel = np.zeros((B, Td * R, M), np.float32); fm = np.zeros((B, Td * R), np.float32); st = np.zeros((B, Td), np.float32)
    for i, (t, m) in enumerate(items):
        txt[i, :len(t)] = t; cm[i, :len(t)] = 1; mel[i, :len(m)] = (m - mu) / sd; fm[i, :len(m)] = 1; st[i, math.ceil(len(m) / R) - 1:] = 1
    return txt, cm, mel, fm, st


def align_stats(al, nc, nd):
    """al (Td, Tc) for one utterance (valid part nd x nc). focus = mean peak, corr = Pearson(centroid, step), diag = mass within +-max(2, 15% of Tc) of the straight line."""
    al = al[:nd, :nc]; j = np.arange(nc); cen = al @ j; peak = al.max(1).mean(); ent = -(al * np.log(al + 1e-12)).sum(1).mean()
    corr = float(np.corrcoef(cen, np.arange(nd))[0, 1]) if nd > 2 and cen.std() > 1e-9 else 0.0
    band = max(2, 0.15 * nc); diag = np.mean([al[t, np.abs(j - (t + 0.5) / nd * nc) <= band].sum() for t in range(nd)])
    return float(peak), corr, float(diag), float(ent)


if __name__ == "__main__":
    data, texts = load(a.data); rng = np.random.default_rng(a.seed); order = rng.permutation(len(data)); nval = 8 if a.smoke else 60
    val = [data[i] for i in order[:nval]]; train = [data[i] for i in order[nval:]]
    if a.smoke: train = train[:48]
    allm = np.concatenate([m for _, m in train]); mu = allm.mean(0); sd = allm.std() + 1e-6
    p = T.init_r(R, M=M, He=a.He, Hd=a.Hd, A=a.A, seed=a.seed); nparam = sum(v.size for v in p.values())
    print(f"train {len(train)} val {len(val)} params {nparam} frames/utt median {int(np.median([len(m) for _, m in train]))} chars median {int(np.median([len(t) for t, _ in train]))}", flush=True)
    m1 = {k: np.zeros_like(v) for k, v in p.items()}; m2 = {k: np.zeros_like(v) for k, v in p.items()}
    grp = lambda k: "enc" if k in ("emb", "c1w", "c1b", "c2w", "c2b", "lfw", "lfb", "lbw", "lbb") else "att" if k in ("Wq", "Wm", "Wl", "ba", "va", "Kf") else "post" if k[0] == "n" else "dec"
    run = None
    if a.wandb:
        import wandb; run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="47_tacotron2", name="tacotron2" + ("-smoke" if a.smoke else "") + a.tag,
                                       mode=os.environ.get("WANDB_MODE", "offline"), dir=a.out, config=dict(vars(a), params=nparam, ntrain=len(train)))
    vb = make_batch(val, mu, sd); snap_i = 0; snaps = []; hist = []; step = 0; best = 1e9; bestp = None
    nb = len(train) // a.bs; tcount = 0; ep = 0; stopped = False; tl = time.time()
    while not stopped:
        ep += 1; perm = rng.permutation(len(train)); chunks = [perm[i:i + a.bs * 8] for i in range(0, len(perm), a.bs * 8)]; te = time.time()
        batches = []
        for ch in chunks:  # bucket by frames inside chunks of 8 batches to cut padding
            ch = sorted(ch, key=lambda i: len(train[i][1])); batches += [ch[i:i + a.bs] for i in range(0, len(ch) - a.bs + 1, a.bs)]
        for bi in rng.permutation(len(batches)):
            items = [train[j] for j in batches[bi]]; txt, cm, mel, fm, st = make_batch(items, mu, sd); Td = mel.shape[1] // R
            dm1 = ((rng.random((Td, len(items), 64)) > 0.5) * 2.0).astype(np.float32); dm2 = ((rng.random((Td, len(items), 64)) > 0.5) * 2.0).astype(np.float32)
            tb = time.time(); L, G, aux = T.loss_grads(p, txt, cm, mel, fm, st, R, dm1, dm2)
            if a.no_loc: G["Kf"][:] = 0; G["Wl"][:] = 0
            gg = {n: 0.0 for n in ("enc", "att", "dec", "post")}
            for k in G: gg[grp(k)] += float((G[k] ** 2).sum())
            gn = math.sqrt(sum(gg.values())); s = min(1.0, a.clip / (gn + 1e-9)); step += 1; lr = a.lr * 0.5 ** (step / a.lr_half); b1, b2 = 0.9, 0.999; upd = 0; wn = 0
            for k in p:
                g = G[k] * s; m1[k] = b1 * m1[k] + (1 - b1) * g; m2[k] = b2 * m2[k] + (1 - b2) * g * g
                d = -lr * (m1[k] / (1 - b1 ** step)) / (np.sqrt(m2[k] / (1 - b2 ** step)) + 1e-8); p[k] += d; upd += float((d ** 2).sum()); wn += float((p[k] ** 2).sum())
            tcount += fm.sum(); dt = time.time() - tb
            if run and step % 10 == 0:
                run.log(dict(loss=L, L_pre=aux["L_pre"], L_post=aux["L_post"], L_stop=aux["L_stop"], grad_norm=gn, clip_scale=s, lr=lr, frames_per_s=fm.sum() / dt, step_secs=dt,
                             w_norm=math.sqrt(wn), upd_norm=math.sqrt(upd), upd_over_w=math.sqrt(upd / wn), **{f"gnorm_{n}": math.sqrt(v) for n, v in gg.items()}), step=step)
            if step % a.eval_every == 0 or step == a.steps or (time.time() - t0) / 60 > a.deadline:
                tv = time.time(); Lv, _, av = T.loss_grads(p, *vb[:2], vb[2], vb[3], vb[4], R, want_grads=False); al = av["alpha"]
                ndv = [math.ceil(len(m) / R) for _, m in val]; ncv = [len(t) for t, _ in val]; sts = np.array([align_stats(al[i], ncv[i], ndv[i]) for i in range(len(val))])
                ni = min(len(val), 8); pre, post, fal, stop_at = T.synth(p, vb[0][:ni], vb[1][:ni], R, M, max_steps=2 * max(ndv))
                fst = [align_stats(fal[i], ncv[i], ndv[i]) for i in range(ni) if fal.shape[1] >= ndv[i]]; ratio = np.mean([(stop_at[i] + 1) / ndv[i] if stop_at[i] >= 0 else 2.0 for i in range(ni)])
                fcorr = float(np.mean([x[1] for x in fst])) if fst else 0.0; fdiag = float(np.mean([x[2] for x in fst])) if fst else 0.0
                row = dict(step=step, epoch=ep, secs=time.time() - t0, train_loss=float(L), val_L_pre=av["L_pre"], val_L_post=av["L_post"], val_L_stop=av["L_stop"], val_loss=float(Lv),
                           align_focus=float(sts[:, 0].mean()), align_corr=float(sts[:, 1].mean()), align_diag=float(sts[:, 2].mean()), align_entropy=float(sts[:, 3].mean()),
                           free_stop_ratio=float(ratio), free_align_corr=fcorr, free_align_diag=fdiag, lr=lr, grad_norm=gn, eval_secs=time.time() - tv)
                hist.append(row); print(json.dumps(row), flush=True); snaps.append((step, al[0, :ndv[0], :ncv[0]].copy()))
                if run: run.log({**{k: v for k, v in row.items() if k not in ("step",)}, "align_peak_hist": __import__("wandb").Histogram(np.array([x[0] for x in sts]))}, step=step)
                if Lv < best: best = float(Lv); bestp = {k: v.copy() for k, v in p.items()}
                if time.time() - tv > a.stage_timeout: print("eval pass exceeded stage timeout", flush=True)
            if step >= a.steps or (time.time() - t0) / 60 > a.deadline: stopped = True; print("done" if step >= a.steps else "deadline hit", flush=True); break
    sfx = "_smoke" if a.smoke else a.tag; np.savez(f"{a.out}/params{sfx}.npz", mu=mu, sd=sd, **p)
    np.savez(f"{a.out}/align_snaps{sfx}.npz", steps=np.array([s for s, _ in snaps]), **{f"a{s}": x for s, x in snaps}, ids=np.array([0]))
    json.dump(dict(hist=hist, args=vars(a), params=nparam, ntrain=len(train), best_val=best, secs=time.time() - t0, val_text=[str(texts[i]) for i in order[:nval]]), open(f"{a.out}/train{sfx}.json", "w"), indent=1)
    if run: run.summary["best_val_loss"] = best; run.finish()
