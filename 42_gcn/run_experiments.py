"""Main run + ablations on real Cora, many seeds. Every (config, seed) trains one GCN, logs per-epoch to wandb
(project papers-from-scratch, group 42_gcn) and dumps a raw json log.
  python run_experiments.py --seeds 10 --tag local         full local run
  python run_experiments.py --smoke                        every code path, 1 seed, 3 epochs, tag smoke
Stops launching new runs once --deadline-min is used up and still writes results + figures."""
import argparse, json, time
from pathlib import Path
import numpy as np
import gcn

HERE = Path(__file__).resolve().parent
CONFIGS = {  # name -> (depth, propagation kind)
    "main_d2_renorm": (2, "renorm"),
    "depth1": (1, "renorm"), "depth3": (3, "renorm"), "depth4": (4, "renorm"),
    "norm_ipa": (2, "ipa"), "norm_sym": (2, "sym"), "norm_raw": (2, "raw"),
    "mlp": (2, "mlp"),
}


def wandb_run(tag, cfg, seed, depth, kind, epochs):
    try:
        import wandb
        return wandb.init(project="papers-from-scratch", group="42_gcn", job_type=cfg, name=f"{tag}-{cfg}-s{seed}", reinit=True,
                          config=dict(paper="1609.02907", tag=tag, config=cfg, seed=seed, depth=depth, kind=kind, hidden=16, dropout=0.5,
                                      l2=5e-4, lr=0.01, epochs=epochs, patience=10, dataset="cora_planetoid_140_500_1000"),
                          settings=wandb.Settings(init_timeout=90))
    except Exception as e:  # never let logging kill the run
        print("wandb init failed, continuing without:", repr(e)[:200], flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--tag", default="local")
    ap.add_argument("--deadline-min", type=float, default=1e9); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.epochs, a.tag = 1, 3, "smoke"
    T0 = time.time()
    (HERE / "logs").mkdir(exist_ok=True)
    X, A, y, split = gcn.load_cora()
    print(f"cora X{X.shape} edges {int(A.sum() // 2)} train/val/test {[len(v) for v in split.values()]}", flush=True)
    Ahat = {k: gcn.propagation_matrix(A, k) for k in {v[1] for v in CONFIGS.values()}}
    results, stop = [], False
    for seed in range(a.seed0, a.seed0 + a.seeds):
        for cfg, (depth, kind) in CONFIGS.items():
            if (time.time() - T0) / 60 > a.deadline_min:
                print("deadline reached, stopping before", cfg, seed, flush=True); stop = True; break
            run = None if a.no_wandb else wandb_run(a.tag, cfg, seed, depth, kind, a.epochs)
            t0 = time.time()
            h = gcn.train(X, y, split, Ahat[kind], depth=depth, epochs=a.epochs, seed=seed, log=(lambda d: run.log(d)) if run else None)
            W = h.pop("weights")
            bv = int(np.argmax(h["val_acc"]))
            r = dict(cfg=cfg, depth=depth, kind=kind, seed=seed, stop_epoch=h["stop_epoch"], test_acc=h["test_acc_final"],
                     val_acc=h["val_acc_final"], train_acc=h["train_acc"][-1], test_at_best_val_acc=h["test_acc"][bv],
                     best_val_epoch=bv + 1, train_s=time.time() - t0)
            if run:
                import wandb
                run.log({"w0_hist": wandb.Histogram(W[0].ravel()), "wlast_hist": wandb.Histogram(W[-1].ravel())})
                for k, v in r.items():
                    if k not in ("cfg", "kind"):
                        run.summary[k] = v
                run.finish()
            json.dump(dict(result=r, history=h), open(HERE / "logs" / f"{a.tag}_{cfg}_s{seed}.json", "w"))
            results.append(r)
            print(f"[{(time.time() - T0) / 60:5.1f}m] {cfg:15s} seed {seed} stop {r['stop_epoch']:3d} test {r['test_acc']:.3f} val {r['val_acc']:.3f} ({r['train_s']:.1f}s)", flush=True)
        if stop:
            break
    json.dump(results, open(HERE / "logs" / f"{a.tag}_results.json", "w"), indent=1)
    import figures  # figures + ablation table; a failure here should be loud
    figures.make(a.tag)
    if not a.no_wandb and results:
        try:
            import wandb
            run = wandb.init(project="papers-from-scratch", group="42_gcn", job_type="summary", name=f"{a.tag}-summary", reinit=True)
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
