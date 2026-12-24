"""Experiment driver. Every experiment is its own subprocess (hard timeout + deadline checked inside the optimiser loop).

  python run_experiments.py --mode smoke                 # real data, every code path, tiny
  python run_experiments.py --mode local                 # scaled-down grid for the Mac
  python run_experiments.py --mode full --deadline-min 110 --jobs 3   # Kaggle grid
  python run_experiments.py --one NAME --tag T --size S --evals N      # internal

Logs: logs/<tag>_<name>.json (config, rows, summary), figures/out_<tag>_<name>.png (content | result | style).
"""
import os, sys, json, time, argparse, subprocess
os.environ.setdefault("WANDB_CONSOLE", "off")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L5 = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]

# name -> overrides on the base config
BASE = dict(content="eiffel.jpg", style="starry_night.jpg", beta=1e3, method="lbfgs", pool="avg", lr=5.0,
            content_layer="conv4_2", style_layers=L5, init="noise")
EXPS = {
    "main_starry": {},
    "main_wave": dict(style="great_wave.jpg"),
    "beta_1e2": dict(beta=1e2), "beta_1e4": dict(beta=1e4), "beta_1e5": dict(beta=1e5),
    "maxpool": dict(pool="max"),
    "adam_lr2": dict(method="adam", lr=2.0), "adam_lr10": dict(method="adam", lr=10.0),
    "content_conv2_2": dict(content_layer="conv2_2"),
    "init_content": dict(init="content"),
    "style_to_conv1_1": dict(style_layers=L5[:1]), "style_to_conv2_1": dict(style_layers=L5[:2]),
    "style_to_conv3_1": dict(style_layers=L5[:3]), "style_to_conv4_1": dict(style_layers=L5[:4]),
}
SMOKE = ["main_starry", "maxpool", "adam_lr2", "init_content", "style_to_conv2_1", "content_conv2_2"]  # touches every code path


def run_one(name, tag, size, evals, deadline):
    import vgg, nst
    from PIL import Image
    cfg = dict(BASE); cfg.update(EXPS[name]); cfg.update(name=name, tag=tag, size=size, evals=evals, seed=0)
    net = vgg.VGG(pool=cfg["pool"])
    c = nst.load_image(cfg["content"], size); s = nst.load_image(cfg["style"], size)
    prob = nst.Problem(net, c, s, alpha=1.0, beta=cfg["beta"], content_layer=cfg["content_layer"], style_layers=cfg["style_layers"])
    rng = np.random.default_rng(0)
    x0 = (prob.c0.copy() if cfg["init"] == "content" else rng.normal(0, 20, c.shape).astype(np.float32))
    run = None
    try:
        import wandb
        run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="33_neural_style_transfer",
                         name="%s_%s" % (tag, name), config={k: str(v) if isinstance(v, list) else v for k, v in cfg.items()},
                         mode=os.environ.get("WANDB_MODE", "offline"), settings=wandb.Settings(console="off"), reinit=True)
    except Exception as e:  # wandb is optional at runtime; the JSON log is the source of truth
        print("wandb off:", repr(e), flush=True)
    rows, snaps = [], {}

    def log(r, xv):
        rows.append(r)
        if run is not None:
            d = dict(r)
            if r["eval"] % 50 == 1:
                d["hist_pixels"] = wandb.Histogram((xv + vgg.BGR_MEAN.astype(xv.dtype)).ravel())
            run.log(d, step=r["eval"])

    t0 = time.time()
    y = nst.optimise(prob, x0, cfg["method"], evals, lr=cfg["lr"], log=log, deadline=deadline)
    wall = time.time() - t0
    # final raw (unweighted) losses on a fixed footing: content layer as configured, style on the configured layers
    L, g, parts = prob.loss_grad(y, parts=True)
    summ = dict(wall_s=wall, final_loss=float(L), raw_content=float(parts["content"]), raw_style=float(parts["style"]),
                per_layer={k: float(v) for k, v in parts["per_layer"].items()}, evals_done=rows[-1]["eval"] if rows else 0,
                hit_deadline=bool(deadline and time.time() > deadline), n_keys=len(rows[0]) if rows else 0)
    if run is not None:
        run.summary.update({k: v for k, v in summ.items() if not isinstance(v, dict)}); run.finish()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    keep = rows if len(rows) <= 400 else rows[::len(rows) // 400] + [rows[-1]]
    json.dump(dict(config=cfg, summary=summ, rows=keep), open(os.path.join(HERE, "logs", "%s_%s.json" % (tag, name)), "w"))
    Image.fromarray(np.concatenate([c, vgg.deprocess(y.astype(np.float64)), s], 1)).save(
        os.path.join(HERE, "figures", "out_%s_%s.png" % (tag, name)))
    print("done %s %s: loss %.4g content %.4g style %.4g in %.0fs (%d evals)" % (tag, name, L, summ["raw_content"], summ["raw_style"], wall, summ["evals_done"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "local", "full"])
    ap.add_argument("--one"); ap.add_argument("--tag", default="x"); ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--evals", type=int, default=100); ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--deadline-min", type=float, default=110.0); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.one:
        run_one(a.one, a.tag, a.size, a.evals, a.deadline or None)
        return
    start = time.time(); deadline = start + a.deadline_min * 60
    plan = {"smoke": (SMOKE, 48, 12, "smoke"), "local": (list(EXPS), 96, 100, "local"), "full": (list(EXPS), 224, 300, "full")}[a.mode]
    names, size, evals, tag = plan
    import vgg; vgg.load_weights()  # download + convert once before forking jobs
    for n in {"eiffel.jpg", "starry_night.jpg", "great_wave.jpg"}:
        import nst; nst.load_image(n, 16)
    pending, running, status = list(names), [], {}
    per_job_cap = max(60, (deadline - time.time()))  # hard kill = whatever is left of the run
    while pending or running:
        for p, n, t in list(running):
            rc = p.poll()
            if rc is None and time.time() - t > per_job_cap:
                p.kill(); rc = -9
            if rc is not None:
                running.remove((p, n, t)); status[n] = rc
        while pending and len(running) < a.jobs and time.time() < deadline - 30:
            n = pending.pop(0)
            cmd = [sys.executable, "-W", "ignore", __file__, "--one", n, "--tag", tag, "--size", str(size), "--evals", str(evals),
                   "--deadline", str(deadline)]
            running.append((subprocess.Popen(cmd), n, time.time()))
        if pending and time.time() >= deadline - 30 and not running:
            for n in pending:
                status[n] = "skipped_deadline"
            pending = []
        time.sleep(1)
    json.dump(dict(mode=a.mode, size=size, evals=evals, status=status, wall_s=time.time() - start),
              open(os.path.join(HERE, "logs", "driver_%s.json" % tag), "w"), indent=1)
    bad = {k: v for k, v in status.items() if v != 0}
    print("driver:", status, flush=True)
    sys.exit(1 if bad and a.mode == "smoke" else 0)


if __name__ == "__main__":
    main()
