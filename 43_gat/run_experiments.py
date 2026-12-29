"""Main run + ablations on real Cora / Citeseer, many seeds. Every (config, seed) trains one net, logs per-epoch to wandb
(project papers-from-scratch, group 43_gat) and dumps a raw json log (+ attention coefficients of seed 0 as npz).
  python run_experiments.py --seeds 10 --tag local          full run
  python run_experiments.py --smoke                         every code path, 1 seed, 3 epochs, tag smoke
  --cfgs a,b  runs only those configs (to split a run over processes); aggregate + figures: python figures.py <tag>
Stops launching new runs once --deadline-min is used up and still writes results + figures."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import gat

HERE = Path(__file__).resolve().parent
CONFIGS = {  # name -> (dataset, mode, heads, hidden per head)
    "main_gat": ("cora", "gat", 8, 8), "uniform": ("cora", "uniform", 8, 8), "gcn": ("cora", "gcn", 8, 8),
    "heads1": ("cora", "gat", 1, 8), "heads1_f64": ("cora", "gat", 1, 64),
    "citeseer_featdrop": ("citeseer", "gat", 8, 8), "citeseer_gat": ("citeseer", "gat", 8, 8), "citeseer_uniform": ("citeseer", "uniform", 8, 8), "citeseer_gcn": ("citeseer", "gcn", 8, 8),
}
P_FEAT = {"citeseer_featdrop": 0.6}  # authors' dropout on the transformed features


def wandb_run(tag, cfg, seed, ds, mode, heads, hid, epochs):
    try:
        import wandb
        return wandb.init(project="papers-from-scratch", group="43_gat", job_type=cfg, name=f"{tag}-{cfg}-s{seed}", reinit=True,
                          config=dict(paper="1710.10903", tag=tag, config=cfg, seed=seed, dataset=ds, mode=mode, heads=heads, hidden=hid,
                                      dropout_in=0.6, dropout_att=0.6, dropout_feat=P_FEAT.get(cfg, 0.0), l2=5e-4, lr=0.005, max_epochs=epochs, patience=100),
                          settings=wandb.Settings(init_timeout=90))
    except Exception as e:  # never let logging kill the run
        print("wandb init failed, continuing without:", repr(e)[:200], flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1000); ap.add_argument("--tag", default="local")
    ap.add_argument("--cfgs", default=",".join(CONFIGS)); ap.add_argument("--deadline-min", type=float, default=1e9)
    ap.add_argument("--child", action="store_true"); ap.add_argument("--finish-only", action="store_true"); ap.add_argument("--run-timeout", type=int, default=150)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no-wandb", action="store_true"); ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.epochs, a.tag = 1, 3, "smoke"
    T0 = time.time()
    (HERE / "logs").mkdir(exist_ok=True)
    if not a.child and not a.finish_only:
        # Kaggle hung twice at the 17th wandb.init/finish of one long process (same run index both times, training itself fine).
        # So the parent trains each (config, seed) in its own child process with a hard timeout; a hung wandb dies with the child
        # and the run is retried once with wandb off.
        wb_dead = a.no_wandb  # Kaggle v3: after ~26 wandb inits every later child hung to its timeout (7 min each, 8 of 10 seeds never ran). One failure turns wandb off for the rest.
        for seed in range(a.seed0, a.seed0 + a.seeds):
            for cfg in a.cfgs.split(","):
                if (time.time() - T0) / 60 > a.deadline_min:
                    print("deadline reached, stopping before", cfg, seed, flush=True); break
                if (HERE / "logs" / f"{a.tag}_{cfg}_s{seed}.json").exists():
                    continue
                for nw in ([False, True] if not wb_dead else [True]):
                    cmd = [sys.executable, __file__, "--child", "--cfgs", cfg, "--seeds", "1", "--seed0", str(seed), "--epochs", str(a.epochs), "--tag", a.tag,
                           "--no-figures"] + (["--no-wandb"] if nw else [])
                    try:
                        subprocess.run(cmd, timeout=a.run_timeout, check=True)
                        break
                    except Exception as e:
                        print(f"child {cfg} seed {seed} no_wandb={nw} failed: {repr(e)[:120]}", flush=True)
                        wb_dead = wb_dead or not nw
            else:
                continue
            break
        if not a.no_figures:
            try:
                subprocess.run([sys.executable, __file__, "--finish-only", "--tag", a.tag] + (["--no-wandb"] if wb_dead else []), timeout=400)
            except Exception as e:
                print("finish step failed:", repr(e)[:120], flush=True)
                import figures; figures.make(a.tag)  # figures alone, no wandb
        print("done in %.1f min" % ((time.time() - T0) / 60), flush=True)
        return
    if a.finish_only:
        a.cfgs = ""
    data = {}
    for cfg in [c for c in a.cfgs.split(",") if c]:
        ds = CONFIGS[cfg][0]
        if ds not in data:
            data[ds] = gat.load_planetoid(ds)
            X, g, y, sp_ = data[ds]
            print(f"{ds} X{X.shape} undirected edges {(len(g['src']) - g['n']) // 2} train/val/test {[len(v) for v in sp_.values()]}", flush=True)
    stop = False
    for seed in range(a.seed0, a.seed0 + a.seeds):
        for cfg in [c for c in a.cfgs.split(",") if c]:
            ds, mode, heads, hid = CONFIGS[cfg]
            if (time.time() - T0) / 60 > a.deadline_min:
                print("deadline reached, stopping before", cfg, seed, flush=True); stop = True; break
            X, g, y, split = data[ds]
            run = None if a.no_wandb else wandb_run(a.tag, cfg, seed, ds, mode, heads, hid, a.epochs)
            t0 = time.time()
            h = gat.train(X, g, y, split, mode=mode, heads=heads, hid=hid, epochs=a.epochs, seed=seed, log=(lambda d: run.log(d)) if run else None, p_feat=P_FEAT.get(cfg, 0.0))
            net, params = h.pop("net"), h.pop("params")
            r = dict(cfg=cfg, dataset=ds, mode=mode, heads=heads, hid=hid, seed=seed, stop_epoch=h["stop_epoch"], ckpt_epoch=h["ckpt_epoch"],
                     test_acc=h["test_acc_final"], val_acc=h["val_acc_final"], test_acc_at_stop=h["test_acc_at_stop"], train_acc=h["train_acc"][-1],
                     train_s=time.time() - t0)
            attn = None
            if mode == "gat":  # attention of the restored checkpoint, eval mode, both layers
                net.forward(X, False)
                al = [c["alpha"] for c in net.cache]
                attn = [gat.attn_stats(x, g, y) for x in al]
                for i, s in enumerate(attn):
                    r[f"attn{i + 1}_norm_entropy"] = s["norm_entropy_mean"]; r[f"attn{i + 1}_same_label"] = s["same_label_mass"]
                    r[f"attn{i + 1}_same_label_uniform"] = s["same_label_uniform"]
                if seed == a.seed0:
                    np.savez_compressed(HERE / "logs" / f"{a.tag}_{cfg}_s{seed}_attn.npz", alpha1=al[0].astype(np.float32), alpha2=al[1].astype(np.float32),
                                        src=g["src"], dst=g["dst"], labels=y)
            if run:
                import wandb
                run.log({"W1_hist": wandb.Histogram(params[0].ravel()), "W2_hist": wandb.Histogram(params[4].ravel())})
                if attn:
                    run.log({"attn1_hist": wandb.Histogram(np_histogram=(np.array(attn[0]["alpha_hist"]), np.linspace(0, 1, 51)))})
                for k, v in r.items():
                    if k not in ("cfg", "dataset", "mode"):
                        run.summary[k] = v
                run.finish()
            json.dump(dict(result=r, history=h, attn=attn), open(HERE / "logs" / f"{a.tag}_{cfg}_s{seed}.json", "w"))
            print(f"[{(time.time() - T0) / 60:5.1f}m] {cfg:17s} seed {seed} stop {r['stop_epoch']:4d} ckpt {r['ckpt_epoch']:4d} test {r['test_acc']:.3f} "
                  f"val {r['val_acc']:.3f} ({r['train_s']:.1f}s)", flush=True)
        if stop:
            break
    if not a.no_figures or a.finish_only:
        import figures  # aggregates every logs/<tag>_*.json (so split runs combine), figures + table
        results = figures.make(a.tag)
        if not a.no_wandb and results:
            try:
                import wandb
                run = wandb.init(project="papers-from-scratch", group="43_gat", job_type="summary", name=f"{a.tag}-summary", reinit=True)
                rows = figures.table(results)
                run.log({"ablation_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
                for r in rows:
                    run.summary[f"{r['cfg']}_test_mean"] = r["test_mean"]
                run.finish()
            except Exception as e:
                print("wandb summary failed:", repr(e)[:200], flush=True)
    print("done in %.1f min" % ((time.time() - T0) / 60), flush=True)


if __name__ == "__main__":
    main()
