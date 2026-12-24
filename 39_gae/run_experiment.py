"""GAE experiments: lambda x gamma sweep of vanilla policy gradient (CartPole-v1, Acrobot-v1) + bias/variance study + figures.
  python run_experiment.py --stage train --envs cartpole --seeds 3 --tag local      (policy-gradient sweep)
  python run_experiment.py --stage study --tag local                                (estimator bias/variance vs MC rollouts)
  python run_experiment.py --smoke                                                  (every code path, tiny sizes, real envs)
wandb: project papers-from-scratch, group 39_gae, offline unless WANDB_MODE says otherwise. Seed == seed0 of every config is logged to
wandb (the other seeds go to logs/*.json only, to keep the number of wandb runs sane)."""
import argparse, itertools, json, os, sys, time
from multiprocessing import Pool
import numpy as np
from gae import train
from estimator_study import run_study, LAMS, GAMMAS

ENVS = {"cartpole": "CartPole-v1", "acrobot": "Acrobot-v1"}
os.environ.setdefault("WANDB_MODE", "offline")


def wb_init(name, cfg, job_type):
    import wandb
    return wandb.init(project="papers-from-scratch", group="39_gae", name=name, config=cfg, job_type=job_type, reinit="finish_previous",
                      settings=wandb.Settings(silent=True, console="off"))


def job(a):
    env, gamma, lam, seed, iters, batch, tag, use_wandb, deadline = a
    name = f"{tag}_{env}_g{gamma}_l{lam}_s{seed}"
    if deadline is not None and time.time() > deadline:
        return f"{name} SKIPPED (deadline)"
    run = wb_init(name, dict(env=env, gamma=gamma, lam=lam, seed=seed, iters=iters, batch_steps=batch, tag=tag), "train") if use_wandb else None
    H, _, _ = train(ENVS[env], gamma, lam, seed, iters, batch, log=(lambda row: run.log(row)) if run else None, deadline=deadline)
    if run:
        run.summary["final_return_last5"] = float(np.nanmean(H["ep_return_mean"][-5:])) if H["ep_return_mean"] else float("nan")
        run.finish()
    H["wandb"] = bool(run)
    json.dump(H, open(f"logs/{name}.json", "w"))
    last = float(np.nanmean(H["ep_return_mean"][-5:])) if H["ep_return_mean"] else float("nan")
    line = f"{name} iters_done={len(H['iter'])} last5_return={last:.1f} wall={H['wall_sec']:.0f}s"
    print(line, flush=True)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["train", "study", "all"])
    ap.add_argument("--envs", nargs="+", default=["cartpole", "acrobot"])
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--gammas", type=float, nargs="+", default=GAMMAS); ap.add_argument("--lams", type=float, nargs="+", default=LAMS)
    ap.add_argument("--cp-iters", type=int, default=40); ap.add_argument("--ac-iters", type=int, default=60)
    ap.add_argument("--batch", type=int, default=2000); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--tag", default="local"); ap.add_argument("--deadline-min", type=float, default=None)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--study-states", type=int, default=100)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    t0 = time.time(); deadline = t0 + a.deadline_min * 60 if a.deadline_min else None
    os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
    study_kw = dict(n_states=a.study_states)
    if a.smoke:
        a.tag, a.seeds, a.gammas, a.lams, a.cp_iters, a.ac_iters, a.batch, a.stage = "smoke", 1, [0.99], [0.0, 0.95, 1.0], 3, 3, 300, "all"
        study_kw = dict(n_states=6, K=8, K_ref=10, H=100, fit_steps=30, rough_steps=5, gammas=[0.99], lams=[0.0, 0.95, 1.0], target_len=0)
    seeds = range(a.seed0, a.seed0 + a.seeds)
    if a.stage in ("train", "all"):
        jobs = []
        for s, env, g, l in itertools.product(seeds, a.envs, a.gammas, a.lams):  # seed-major: every seed finishes the whole grid first
            jobs.append((env, g, l, s, a.cp_iters if env == "cartpole" else a.ac_iters, a.batch, a.tag, s == a.seed0, deadline))
        print(f"{len(jobs)} training jobs, procs={a.procs}", flush=True)
        if a.procs > 1:
            with Pool(a.procs) as p:
                lines = list(p.imap(job, jobs))
        else:
            lines = [job(j) for j in jobs]
        open(f"logs/{a.tag}_train_summary.log", "w").write("\n".join(lines) + "\n")
    if a.stage in ("study", "all"):
        run = wb_init(f"{a.tag}_estimator_study", dict(tag=a.tag, **{k: v for k, v in study_kw.items() if k != "lams"}), "study")
        def log(row):
            run.log({f"{k}": v for k, v in row.items() if isinstance(v, (int, float))})
        meta, res = run_study(seed=a.seed0, log=log, tag=a.tag, deadline=deadline, **study_kw)
        run.summary.update({f"meta_{k}": v for k, v in meta.items()}); run.finish()
        print("study", meta, flush=True)
    if not a.no_figures:
        import figures
        figures.make_all(a.tag)
    print("done in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
