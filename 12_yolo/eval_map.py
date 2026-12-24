"""Standalone mAP@0.5 evaluation of a trained checkpoint on VOC 2007 val (test labels are not in the trainval
tarball, see JOURNAL entry 2). Forward once, then score the cached predictions under several decode variants:
NMS 0.5 (default), no NMS (paper Sec 2.3 says NMS adds 2-3 mAP), score threshold sweep, 11-point vs area AP.
Also scores a train subset so the val vs train gap is on record. numpy only; pillow only decodes JPEG (voc_data)."""
import argparse, json, os, time
import numpy as np
from yolo_net import YOLO
from yolo_utils import detect, evaluate_map, voc10_ap, C
from voc_data import build, CLASSES


def to_x(imgs):
    return imgs.transpose(0, 3, 1, 2) / 255.0 - 0.5


def forward_all(net, imgs, deadline, bs=32):
    out = []
    for i in range(0, len(imgs), bs):
        if time.time() > deadline:
            raise TimeoutError("eval deadline during forward")
        out.append(net.forward(to_x(imgs[i:i + bs].astype(np.float64)), False))
    return np.concatenate(out)


def score(preds, boxes, deadline, ap_fn=None, **kw):
    dets = []
    for q in preds:
        if time.time() > deadline:
            raise TimeoutError("eval deadline during decode")
        dets.append(detect(q, **kw))
    m, aps = evaluate_map(dets, boxes, ap_fn=ap_fn)
    return m, aps, float(np.mean([len(d) for d in dets]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", default="checkpoints/main.npz")
    a.add_argument("--n-val", type=int, default=0)
    a.add_argument("--n-train", type=int, default=500)
    a.add_argument("--tag", default="eval")
    a.add_argument("--deadline-min", type=float, default=40)
    a.add_argument("--wandb-mode", default="offline")
    a.add_argument("--full-variants", action="store_true", help="also run NMS-off, threshold and AP-definition variants")
    a = a.parse_args()
    t0 = time.time(); deadline = t0 + a.deadline_min * 60
    os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
    net = YOLO(0)
    z = np.load(a.ckpt)
    for k, v in net.params().items():
        assert z[k].shape == v.shape, k
        v[...] = z[k]  # params() returns the live arrays; copy the checkpoint into them
    va_i, va_b = build("val", 112)
    if a.n_val:
        va_i, va_b = va_i[:a.n_val], va_b[:a.n_val]
    res = {"ckpt": a.ckpt, "n_val": len(va_i), "n_gt_val": int(sum(len(b) for b in va_b))}
    t = time.time(); pv = forward_all(net, va_i, deadline); res["fwd_sec_val"] = time.time() - t
    res["pred_stats"] = {"conf_max_mean": float(np.maximum(pv[..., 4], pv[..., 9]).reshape(len(pv), -1).max(1).mean()),
                         "wh_out_mean": float(pv[..., [2, 3, 7, 8]].mean())}
    variants = [("nms0.5_thr0.01_11pt", {})]
    if a.full_variants:
        variants += [("nms0.5_thr0.01_area", dict(ap_fn=voc10_ap)),
                     ("nms_off_thr0.01_11pt", dict(use_nms=False)),
                     ("nms0.5_thr0.05_11pt", dict(score_thr=0.05)),
                     ("nms0.5_thr0.001_11pt", dict(score_thr=0.001)),
                     ("nms0.3_thr0.01_11pt", dict(nms_thr=0.3))]
    res["variants"] = {}
    for name, kw in variants:
        t = time.time(); m, aps, nd = score(pv, va_b, deadline, **kw)
        res["variants"][name] = {"mAP": m, "ap_per_class": aps, "dets_per_img": nd, "sec": time.time() - t}
        print(f"val {name}: mAP@0.5={m:.4f} dets/img={nd:.1f} ({time.time() - t:.0f}s)", flush=True)
    if a.n_train:
        tr_i, tr_b = build("train", 112); tr_i, tr_b = tr_i[:a.n_train], tr_b[:a.n_train]
        m, aps, nd = score(forward_all(net, tr_i, deadline), tr_b, deadline)
        res["train_subset"] = {"n": len(tr_i), "mAP": m, "ap_per_class": aps, "dets_per_img": nd}
        print(f"train[:{len(tr_i)}] nms0.5: mAP@0.5={m:.4f}", flush=True)
    res["total_sec"] = time.time() - t0
    json.dump(res, open(f"logs/{a.tag}.json", "w"), indent=1)
    base = res["variants"]["nms0.5_thr0.01_11pt"]
    row = {"val_map": base["mAP"], "val_dets_per_img": base["dets_per_img"], "n_val": res["n_val"], "n_gt_val": res["n_gt_val"],
           "fwd_sec_val": res["fwd_sec_val"], "img_per_s_fwd": res["n_val"] / res["fwd_sec_val"], "total_sec": res["total_sec"],
           **res["pred_stats"]}
    for c, v in enumerate(base["ap_per_class"]):
        row[f"ap_{CLASSES[c]}"] = v
    for n, v in res["variants"].items():
        row[f"map_{n}"] = v["mAP"]
    if "train_subset" in res:
        row["train_map"] = res["train_subset"]["mAP"]
    import wandb
    wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="12_yolo",
               name=f"yolo-{a.tag}", config=vars(a), mode=a.wandb_mode)
    wandb.log(row); wandb.finish()
    print("wandb keys logged:", len(row), flush=True)
    figures(res, a.tag)


def figures(res, tag):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = res["variants"]["nms0.5_thr0.01_11pt"]
    ap = np.array(base["ap_per_class"], dtype=float)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    ax[0].bar(range(C), ap); ax[0].set_xticks(range(C)); ax[0].set_xticklabels(CLASSES, rotation=70, fontsize=7)
    ax[0].set_title(f"per-class AP@0.5, val n={res['n_val']}, mAP={base['mAP']:.4f}")
    tl = "logs/train_main.json" if os.path.exists("logs/train_main.json") else "train_main.json"
    if os.path.exists(tl):
        L = [r for r in json.load(open(tl)) if "val_map" in r]
        ax[1].plot([r["epoch"] for r in L], [r["val_map"] for r in L], "o-", label="during training (same code)")
        ax[1].axhline(base["mAP"], color="r", ls="--", label="standalone eval of final ckpt")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val mAP@0.5"); ax[1].legend(); ax[1].set_title("training-time val mAP")
    names = list(res["variants"])
    ax[2].barh(range(len(names)), [res["variants"][n]["mAP"] for n in names])
    ax[2].set_yticks(range(len(names))); ax[2].set_yticklabels(names, fontsize=7); ax[2].set_title("decode variants (val mAP@0.5)")
    plt.tight_layout(); plt.savefig(f"figures/{tag}.png", dpi=120)


if __name__ == "__main__":
    main()
