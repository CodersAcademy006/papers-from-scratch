"""3 pretraining seeds for main (alpha 0.1) and nodiv (alpha 0), same downstream protocol as run_kaggle.py. Issue #118.
4 single-threaded processes at a time, every job has a timeout, the whole run has a deadline, finished jobs are skipped on rerun.
  python run_seeds.py --smoke    2-step-scale pass over every code path (real data)
  python run_seeds.py            full run, then logs/seeds_summary.md, logs/seeds_summary.json, figures/seeds_downstream.png"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

smoke = "--smoke" in sys.argv
T0, DEADLINE_MIN = time.time(), 170
SEEDS = [0] if smoke else [0, 1, 2]
NS = [2] if smoke else [2, 5, 10, 25]
T = "sm_" if smoke else ""
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", WANDB_MODE="offline", WANDB_CONSOLE="off")


def job(j):
    name, args = j
    left = DEADLINE_MIN * 60 - (time.time() - T0)
    if os.path.exists(f"logs/{name}.done") or left < 60:
        return
    with open(f"logs/{name}.out", "w") as out:
        try:
            rc = subprocess.run([sys.executable, *args, "--name", name, "--wandb", "--deadline", f"{left / 60:.0f}"] + (["--smoke"] if smoke else []),
                                stdout=out, stderr=subprocess.STDOUT, env=env, timeout=min(left, 3600)).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    if rc == 0:
        open(f"logs/{name}.done", "w").close()
    print(f"[{(time.time() - T0) / 60:6.1f}m] {name} rc={rc}", flush=True)


def run(jobs):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(job, jobs))


def rows(name, n):
    return [r for r in json.load(open(f"logs/{name}.json"))["rows"] if r["n"] == n]


def summarise():
    res = {}
    for arm, keys in (("main", ["probe_random", "probe_pre", "ft_scratch", "ft_pre"]), ("nodiv", ["probe_pre"])):
        for n in NS:
            for k in keys:
                per = []
                for s in SEEDS:
                    names = [f"{T}down_main_p{s}_l{l}" for l in ([0] if smoke else [0, 1, 2])] if arm == "main" else [f"{T}down_nodiv_p{s}"]
                    v = [r[k] for nm in names for r in rows(nm, n)]
                    assert len(v) == (1 if smoke else 3), (arm, n, k, s, v)
                    per.append(float(np.mean(v)))
                res[f"{arm}.{k}.n{n}"] = per
    md = ["| encoder, probe or fine-tune | " + " | ".join(f"n={n}" for n in NS) + " |", "|---" * (len(NS) + 1) + "|"]
    for label, key in [("random + probe", "main.probe_random"), ("main pretrained + probe", "main.probe_pre"), ("nodiv pretrained + probe", "nodiv.probe_pre"),
                       ("scratch, trained on labels", "main.ft_scratch"), ("main pretrained, fine-tuned", "main.ft_pre")]:
        md.append(f"| {label} | " + " | ".join(f"{np.mean(res[f'{key}.n{n}']):.3f} +- {np.std(res[f'{key}.n{n}'], ddof=1) if len(SEEDS) > 1 else 0:.3f}" for n in NS) + " |")
    top = NS[-1]
    gain = np.subtract(res[f"main.probe_pre.n{top}"], res[f"main.probe_random.n{top}"])
    div = np.subtract(res[f"main.probe_pre.n{top}"], res[f"nodiv.probe_pre.n{top}"])
    md += ["", f"Each cell: mean over 3 label seeds, then mean +- sample std over {len(SEEDS)} pretraining seeds (random and scratch do not depend on the pretraining seed).",
           f"Bar 1 (main minus random probe, n={top}, >= 0.05 in every seed): {np.round(gain, 3).tolist()} -> {'met' if (gain >= 0.05).all() else 'MISSED'}",
           f"Bar 2 (main minus nodiv probe, n={top}, mean >= +0.02): per seed {np.round(div, 3).tolist()}, mean {div.mean():+.3f} -> {'met' if div.mean() >= 0.02 else 'MISSED'}"]
    open(f"logs/{T}seeds_summary.md", "w").write("\n".join(md) + "\n")
    json.dump(res, open(f"logs/{T}seeds_summary.json", "w"), indent=1)
    print("\n".join(md))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, key in [("random", "main.probe_random"), ("main pretrained", "main.probe_pre"), ("nodiv pretrained", "nodiv.probe_pre")]:
        v = np.array([res[f"{key}.n{n}"] for n in NS])
        line = ax.plot(NS, v.mean(1), label=label)[0]
        for s in range(v.shape[1]):
            ax.plot(NS, v[:, s], "o", ms=3, color=line.get_color())
    ax.set(xlabel="labelled clips per class", ylabel="test accuracy (12 classes)", title="frozen encoder + probe; dots = pretraining seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"figures/{T}seeds_downstream.png", dpi=150)


os.makedirs("logs", exist_ok=True)
run([(f"{T}pre_{arm}_p{s}", ["pretrain.py", "--steps", "2500", "--alpha", alpha, "--warm", "150", "--tau_decay", "0.999", "--eval_every", "250", "--seed", str(s)])
     for s in SEEDS for arm, alpha in (("main", "0.1"), ("nodiv", "0.0"))])
common = ["--ns", *map(str, NS), "--ft_steps", "150"]
run([(f"{T}down_main_p{s}_l{l}", ["downstream.py", "--ckpt", f"ckpt/{T}pre_main_p{s}.npz", *common, "--seeds", "1", "--seed0", str(l)])
     for s in SEEDS for l in ([0] if smoke else [0, 1, 2])] +
    [(f"{T}down_nodiv_p{s}", ["downstream.py", "--ckpt", f"ckpt/{T}pre_nodiv_p{s}.npz", *common, "--seeds", "3", "--no_ft"]) for s in SEEDS])
summarise()
print(f"total {(time.time() - T0) / 60:.1f} min")
