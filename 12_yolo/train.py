"""Train the shrunk YOLO on VOC 2007 train, eval mAP@0.5 on VOC 2007 val (test labels are not in the
trainval tarball). SGD momentum 0.9, wd 5e-4, LR warm-up then step decay as in Section 2.2, scaled
down. Live wandb, per-epoch deadline and whole-run deadline, checkpoint every epoch."""
import argparse, json, os, time
import numpy as np
from yolo_net import YOLO
from yolo_utils import encode, detect, evaluate_map, S, B, C
from yolo_loss import yolo_loss
from optimizer import SGDMomentum
from voc_data import build


def augment(img, boxes, rng):
    """img (H,W,3) uint8, boxes (K,6). hflip, translate up to 20%, exposure 1/1.5..1.5 (paper Sec 2.2)."""
    H = img.shape[0]
    img = img.astype(np.float64)
    b = boxes.copy()
    if rng.random() < 0.5:
        img = img[:, ::-1]
        b[:, [0, 2]] = 1 - b[:, [2, 0]]
    dx, dy = rng.uniform(-0.2, 0.2, 2)
    sx, sy = int(round(dx * H)), int(round(dy * H))
    out = np.full_like(img, 127.0)
    ys, xs = slice(max(0, sy), H + min(0, sy)), slice(max(0, sx), H + min(0, sx))
    yd, xd = slice(max(0, -sy), H + min(0, -sy)), slice(max(0, -sx), H + min(0, -sx))
    out[ys, xs] = img[yd, xd]
    b[:, [0, 2]] += sx / H
    b[:, [1, 3]] += sy / H
    b[:, :4] = np.clip(b[:, :4], 0, 1)
    keep = ((b[:, 2] - b[:, 0]) > 0.02) & ((b[:, 3] - b[:, 1]) > 0.02)
    out = np.clip(out * rng.uniform(1 / 1.5, 1.5), 0, 255)
    return out, b[keep]


def to_x(imgs):
    return imgs.transpose(0, 3, 1, 2) / 255.0 - 0.5


def evaluate(net, imgs, boxes, bs=64):
    dets = []
    conf_max = []
    for i in range(0, len(imgs), bs):
        p = net.forward(to_x(imgs[i:i + bs].astype(np.float64)), False)
        for q in p:
            dets.append(detect(q))
            conf_max.append(max(q[..., 4].max(), q[..., 9].max()))
    m, aps = evaluate_map(dets, boxes)
    return m, aps, float(np.mean([len(d) for d in dets])), float(np.mean(conf_max))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--bs", type=int, default=16)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--warmup", type=int, default=3)
    a.add_argument("--decay-at", type=str, default="0.6,0.85")
    a.add_argument("--n-train", type=int, default=0)
    a.add_argument("--n-val", type=int, default=0)
    a.add_argument("--eval-every", type=int, default=2)
    a.add_argument("--epoch-timeout", type=float, default=900)
    a.add_argument("--deadline-min", type=float, default=240)
    a.add_argument("--no-aug", action="store_true")
    a.add_argument("--tag", default="main")
    a.add_argument("--wandb-mode", default="online")
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    tr_i, tr_b = build("train", 112)
    va_i, va_b = build("val", 112)
    if args.n_train: tr_i, tr_b = tr_i[:args.n_train], tr_b[:args.n_train]
    if args.n_val: va_i, va_b = va_i[:args.n_val], va_b[:args.n_val]
    net = YOLO(args.seed)
    params = net.params()
    opt = SGDMomentum(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    import wandb
    run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="12_yolo",
                     name=f"yolo-{args.tag}", config=vars(args), mode=args.wandb_mode)
    print("wandb:", getattr(run, "url", None), flush=True)
    d1, d2 = (float(v) for v in args.decay_at.split(","))
    log = []
    os.makedirs("checkpoints", exist_ok=True)
    step = 0
    for ep in range(args.epochs):
        if (time.time() - t_start) / 60 > args.deadline_min:
            print("deadline hit, stopping", flush=True); break
        lr = args.lr * (0.1 + 0.9 * min(1, (ep + 1) / args.warmup)) if ep < args.warmup else args.lr
        lr *= 0.1 if ep >= int(d1 * args.epochs) else 1
        lr *= 0.1 if ep >= int(d2 * args.epochs) else 1
        opt.lr = lr
        order = rng.permutation(len(tr_i))
        t0 = time.time()
        acc = {k: 0.0 for k in ("loss", "xy", "wh", "conf_obj", "conf_noobj", "cls")}
        nseen, gn_sum, nb = 0, 0.0, 0
        for i in range(0, len(order) - args.bs + 1, args.bs):
            if time.time() - t0 > args.epoch_timeout:
                print("epoch timeout", flush=True); break
            idx = order[i:i + args.bs]
            if args.no_aug:
                xb = tr_i[idx].astype(np.float64); bb = [tr_b[j] for j in idx]
            else:
                pairs = [augment(tr_i[j], tr_b[j], rng) for j in idx]
                xb = np.stack([p[0] for p in pairs]); bb = [p[1] for p in pairs]
            obj, box, cls, _, _ = encode(bb)
            pred = net.forward(to_x(xb), True, rng)
            L, d, parts, _ = yolo_loss(pred, obj, box, cls)
            if not np.isfinite(L):
                raise RuntimeError(f"non-finite loss at epoch {ep} step {step}")
            g = net.backward(d / len(idx))
            gn = float(np.sqrt(sum((v ** 2).sum() for v in g.values())))
            opt.step(params, g)
            for k in parts: acc[k] += parts[k]
            acc["loss"] += L; nseen += len(idx); gn_sum += gn; nb += 1; step += 1
            wandb.log({"step_loss": L / len(idx), "grad_norm": gn, "lr": lr}, step=step)
        dt = time.time() - t0
        row = {"epoch": ep + 1, "lr": lr, "train_loss": acc["loss"] / nseen, "grad_norm": gn_sum / max(nb, 1),
               "sec": dt, "img_per_s": nseen / dt, **{f"train_{k}": acc[k] / nseen for k in acc if k != "loss"}}
        pn = float(np.sqrt(sum((v ** 2).sum() for v in params.values())))
        row["param_norm"] = pn
        for k in ("fc1.W", "fc2.W", "c0.W", "c10.W"):
            row[f"wnorm_{k}"] = float(np.linalg.norm(params[k]))
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            t1 = time.time()
            m, aps, nd, cm = evaluate(net, va_i, va_b)
            row.update(val_map=m, mean_dets_per_img=nd, mean_max_conf=cm, eval_sec=time.time() - t1)
            for c, v in enumerate(aps):
                if v == v: row[f"ap_c{c}"] = v
        wandb.log(row, step=step)
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if not k.startswith(("ap_", "wnorm"))}), flush=True)
        np.savez(f"checkpoints/{args.tag}.npz", **params)
        json.dump(log, open(f"logs/train_{args.tag}.json", "w"))
    wandb.finish()


if __name__ == "__main__":
    main()
