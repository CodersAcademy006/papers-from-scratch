"""Train + evaluate scaled-down Faster R-CNN on VOC07 (112px). Two schemes from Section 3.2:
  --mode alt    4-step alternating training (RPN -> detector on those proposals -> RPN on frozen shared trunk -> head on frozen trunk)
  --mode joint  approximate joint training (one net, RPN + head losses summed, no gradient through proposal coordinates)
--deadline is whole-run minutes (checked inside every training loop); the last 15% is reserved for evaluation.
Offline wandb unless a key exists. Writes logs/<tag>.json, checkpoints/<tag>.npz, prints one line per 10 iters."""
import argparse, copy, json, os, sys, time, warnings
import numpy as np
from frcnn import (Net, SIZE, rpn_targets, rpn_loss, propose_batch, head_targets, head_loss, detect_one)
from boxes import evaluate_map, iou_matrix
from optimizer import SGDMomentum
from voc_data import build

# ponytail: Accelerate on macOS raises spurious FP-flag warnings inside matmul even when every result is finite; results are
# asserted finite below, so the warning text is dropped instead of flooding the log.
warnings.filterwarnings("ignore", message=".*in matmul")

p = argparse.ArgumentParser()
p.add_argument("--mode", default="alt", choices=["alt", "joint"])
p.add_argument("--iters", type=int, default=300, help="iterations per stage (alt) ; total = 4x this for joint")
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--lam", type=float, default=1.5, help="Eq.1 lambda; paper 10 for Ncls=256,Nreg=2400 (ratio ~9), ours Ncls=128,Nreg=196 (ratio 1.5)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--deadline", type=float, default=60.0)
p.add_argument("--neval", type=int, default=500, help="val images for mAP / recall")
p.add_argument("--ntrain", type=int, default=0, help="limit training images (smoke)")
p.add_argument("--tag", default=None)
p.add_argument("--wandb", action="store_true")
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.smoke:
    a.iters, a.neval, a.ntrain, a.batch = 4, 24, 64, 4
tag = a.tag or f"{a.mode}_s{a.seed}" + ("_smoke" if a.smoke else "")
os.makedirs("logs", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
T0 = time.time()
rng = np.random.default_rng(a.seed)

# ---------------- data (real VOC07, 112x112 squash-resize, boxes in pixels)
tr_im, tr_bx = build("train", SIZE)
va_im, va_bx = build("val", SIZE)
if a.ntrain:
    tr_im, tr_bx = tr_im[:a.ntrain], tr_bx[:a.ntrain]
tr_gt = [np.c_[b[:, :4] * SIZE, b[:, 4]] for b in tr_bx]            # (K,5) x0,y0,x1,y1,cls
va_gt = [np.c_[b[:, :4] * SIZE, b[:, 4], b[:, 5]] for b in va_bx]   # (K,6) with difficult flag


def batch(idx, flip=True):
    x = tr_im[idx].transpose(0, 3, 1, 2).astype(np.float64) / 255 - 0.5
    gts = [g.copy() for g in (tr_gt[i] for i in idx)]
    if flip:
        for n in range(len(idx)):
            if rng.random() < 0.5:
                x[n] = x[n][:, :, ::-1]
                g = gts[n]; g[:, [0, 2]] = SIZE - g[:, [2, 0]]
    return x, gts


# ---------------- logging
run = None
if a.wandb:
    try:
        import wandb
        run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="13_faster_rcnn", name=tag, config=vars(a),
                         mode=os.environ.get("WANDB_MODE", "offline"), settings=wandb.Settings(init_timeout=60))
    except Exception as ex:
        print("wandb init failed:", repr(ex)[:150], flush=True); run = None
rows, evals = [], []


def gnorm(g):
    return float(np.sqrt(sum((v ** 2).sum() for v in g.values())))


def wnorm(net, pre):
    return float(np.sqrt(sum((v ** 2).sum() for k, v in net.params().items() if k.startswith(pre))))


def log(row):
    rows.append(row)
    if run:
        run.log({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=len(rows))


# ---------------- one training step; train = set of param prefixes that get updated
def step(net, prop_net, train, use_rpn, use_head, opt, lr, stage, it):
    """prop_net: net whose RPN supplies proposals for the head (None = use net's own current RPN). Returns stats row."""
    t0 = time.time()
    idx = rng.choice(len(tr_im), a.batch, replace=False)
    x, gts = batch(idx)
    feat = net.features(x)
    row = dict(stage=stage, it=it, lr=lr)
    g = {}
    dfeat = np.zeros_like(feat)
    if use_rpn:
        s, d = net.rpn_forward(feat)
        tl = [rpn_targets(net.anchors, gt[:, :4], rng) for gt in gts]
        o, dS, dD = rpn_loss(s, d, tl, net.rH * net.rW, a.lam)
        gr, df = net.rpn_backward(dS, dD); g.update(gr); dfeat += df
        row.update(rpn_loss=o["loss"], rpn_cls=o["cls"], rpn_reg=o["reg"], rpn_acc=o["acc"], npos=float(np.mean([len(t["pos"]) for t in tl])))
    if use_head:
        if prop_net is None:
            props = propose_batch(net, feat)  # joint: proposals from the RPN being trained, no gradient through them
        else:
            props = propose_batch(prop_net, prop_net.features(x))
        hs = [head_targets(props[n], gts[n], rng) for n in range(len(idx))]
        rois = np.vstack([np.c_[np.full(len(h[0]), n), h[0]] for n, h in enumerate(hs)])
        lab = np.concatenate([h[1] for h in hs]); tg = np.vstack([h[2] for h in hs])
        cl, rg = net.head_forward(feat, rois)
        o, dc, dr = head_loss(cl, rg, lab, tg)
        gh, df = net.head_backward(dc, dr); g.update(gh); dfeat += df
        row.update(head_loss=o["loss"], head_cls=o["cls"], head_reg=o["reg"], head_acc=o["acc"], nfg=o["nfg"] / len(idx),
                   nprops=float(np.mean([len(q) for q in props])))
    if "t." in train:
        g.update(net.trunk_backward(dfeat))
    g = {k: v for k, v in g.items() if any(k.startswith(pr) for pr in train)}
    gn = gnorm(g)
    if gn > 10:  # ponytail: global-norm clip at 10, not in the paper; guards the from-scratch trunk against early spikes
        g = {k: v * 10 / gn for k, v in g.items()}
    opt.lr = lr
    P = net.params()
    opt.step({k: P[k] for k in g}, g)
    row.update(loss=row.get("rpn_loss", 0) + row.get("head_loss", 0), grad_norm=gn, w_trunk=wnorm(net, "t."), w_rpn=wnorm(net, "r."),
               w_head=wnorm(net, "h."), step_s=time.time() - t0, img_per_s=a.batch / (time.time() - t0), elapsed=time.time() - T0)
    assert np.isfinite(row["loss"]), f"non-finite loss at {stage} it {it}: {row}"
    return row


def run_stage(name, net, prop_net, train, use_rpn, use_head, iters, t_end):
    P = net.params()
    opt = SGDMomentum({k: P[k] for k in P if any(k.startswith(pr) for pr in train)}, a.lr, 0.9, 5e-4)
    t_start = time.time()
    for it in range(iters):
        if time.time() > t_end:
            print(f"[{name}] stopped by time slice at it {it}", flush=True); break
        prog = max(it / iters, (time.time() - t_start) / max(t_end - t_start, 1e-9))
        row = step(net, prop_net, train, use_rpn, use_head, opt, a.lr * (0.1 if prog > 0.75 else 1.0), name, it)
        log(row)
        if it % 10 == 0 or it == iters - 1:
            print(f"[{name}] it {it}/{iters} loss {row['loss']:.3f} " + " ".join(f"{k} {row[k]:.3f}" for k in ("rpn_cls", "rpn_reg", "head_cls", "head_reg", "head_acc") if k in row)
                  + f" gn {row['grad_norm']:.2f} {row['step_s']:.2f}s", flush=True)


# ---------------- evaluation
def evaluate(det, prop, n, name):
    """det: net giving the detector head; prop: net whose RPN gives proposals (same net for a finished Faster R-CNN).
    Returns mAP@0.5 (VOC07 11pt, difficult ignored), RPN recall at IOU 0.5 for top-N proposals vs random-anchor baseline, timings."""
    t0 = time.time(); dets, recall_hits, ngt = [], {N: 0 for N in (5, 10, 20, 40, 64)}, 0
    base_hits = {N: 0 for N in recall_hits}; t_rpn = t_head = 0.0; mean_best = []
    erng = np.random.default_rng(123)
    for s in range(0, n, 16):
        e = min(s + 16, n)
        x = va_im[s:e].transpose(0, 3, 1, 2).astype(np.float64) / 255 - 0.5
        ta = time.time(); fp = prop.features(x); props = propose_batch(prop, fp); t_rpn += time.time() - ta
        fd = fp if det is prop else det.features(x)
        ta = time.time()
        rois = np.vstack([np.c_[np.full(len(q), j), q] for j, q in enumerate(props)])
        cl, rg = det.head_forward(fd, rois)
        t_head += time.time() - ta
        off = 0
        for j, q in enumerate(props):
            dets.append(detect_one(cl[off:off + len(q)], rg[off:off + len(q)], q)); off += len(q)
            g = va_gt[s + j]; g = g[g[:, 5] == 0]
            if len(g):
                iou = iou_matrix(q, g[:, :4]); ngt += len(g); mean_best.append(iou.max(0).mean())
                ai = prop.anchors[erng.permutation(len(prop.anchors))[:64]]; ib = iou_matrix(ai, g[:, :4])
                for N in recall_hits:
                    recall_hits[N] += int((iou[:N].max(0) >= 0.5).sum()); base_hits[N] += int((ib[:N].max(0) >= 0.5).sum())
    m, aps = evaluate_map(dets, va_gt[:n])
    out = dict(name=name, n=n, mAP=m, aps=[float(v) for v in aps], recall={N: recall_hits[N] / max(ngt, 1) for N in recall_hits},
               recall_random_anchors={N: base_hits[N] / max(ngt, 1) for N in base_hits}, mean_best_iou=float(np.mean(mean_best)),
               t_rpn_per_img=t_rpn / n, t_head_per_img=t_head / n, t_eval=time.time() - t0, ngt=ngt)
    print(f"EVAL {name}: mAP {m:.4f} recall@64 {out['recall'][64]:.3f} (random anchors {out['recall_random_anchors'][64]:.3f}) "
          f"rpn {1000 * out['t_rpn_per_img']:.1f} ms/img head {1000 * out['t_head_per_img']:.1f} ms/img", flush=True)
    evals.append(out)
    if run:
        run.log({f"eval/{name}/mAP": m, f"eval/{name}/recall64": out["recall"][64], f"eval/{name}/mean_best_iou": out["mean_best_iou"]})
    return out


def save(net, name):
    np.savez(f"checkpoints/{tag}_{name}.npz", **net.params())


# ---------------- schedules
train_budget = a.deadline * 60 * 0.85
print(f"tag {tag} mode {a.mode} iters {a.iters} batch {a.batch} lr {a.lr} train budget {train_budget / 60:.1f} min", flush=True)
if a.mode == "alt":
    w = {"s1": 1.0, "s2": 1.5, "s3": 0.6, "s4": 0.8}; tot = sum(w.values()); t_cur = T0
    def slice_end(k):
        global t_cur
        t_cur += train_budget * w[k] / tot; return t_cur
    A = Net(a.seed)
    run_stage("s1_rpn", A, None, ("t.", "r."), True, False, a.iters, slice_end("s1"))
    evaluate(A, A, a.neval, "stage1_rpn_proposals")  # mAP here is meaningless (untrained head); only the recall columns count
    B = Net(a.seed + 1)
    run_stage("s2_det", B, A, ("t.", "h."), False, True, a.iters, slice_end("s2"))
    C = copy.deepcopy(B)
    fresh = Net(a.seed + 2)
    for k in ("rpn_conv", "rpn_cls", "rpn_reg"):
        setattr(C, k, getattr(fresh, k))  # paper: shared conv layers come from the detector, RPN-only layers are fresh
    C.anchors = None
    run_stage("s3_rpn", C, None, ("r.",), True, False, a.iters, slice_end("s3"))
    run_stage("s4_head", C, None, ("h.",), False, True, a.iters, slice_end("s4"))
    final = C
    save(A, "stage1"); save(B, "stage2"); save(C, "final")
    evaluate(B, A, a.neval, "stage2_detector_on_stage1_proposals")
    evaluate(final, final, a.neval, "final_unified")
else:
    J = Net(a.seed)
    run_stage("joint", J, None, ("t.", "r.", "h."), True, True, 4 * a.iters, T0 + train_budget)
    final = J
    save(J, "final")
    evaluate(final, final, a.neval, "final_unified")

json.dump(dict(config=vars(a), rows=rows, evals=evals, total_s=time.time() - T0), open(f"logs/{tag}.json", "w"))
if run:
    run.summary["final_mAP"] = evals[-1]["mAP"]; run.finish()
print("DONE", tag, "%.1f min" % ((time.time() - T0) / 60), flush=True)
