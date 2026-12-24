"""Kaggle driver. --smoke: both schemes at tiny size on the REAL VOC data (every code path incl. figures).
--full DEADLINE_MIN: alternating and joint training run in parallel (1 BLAS thread each, Kaggle has ~4 cores), same wall-clock budget,
then figures. Hard kill after the deadline; a failed run is recorded, the other still finishes."""
import json, os, subprocess, sys, time

env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_CONSOLE="off", MPLBACKEND="Agg")
py = sys.executable
T0 = time.time()
summary = {}


def go(tag, args, timeout):
    p = subprocess.Popen([py, "train.py", *args, "--tag", tag, "--wandb"], env=env, stdout=open(f"logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    return tag, p, time.time() + timeout


def wait(jobs):
    while jobs:
        for j in list(jobs):
            tag, p, kill_at = j
            rc = p.poll()
            if rc is None and time.time() > kill_at:
                p.kill(); rc = -9
            if rc is not None:
                summary[tag] = rc; jobs.remove(j); print("job", tag, "rc", rc, "%.1f min" % ((time.time() - T0) / 60), flush=True)
        time.sleep(2)


if "--smoke" in sys.argv:
    wait([go("smoke_alt", ["--mode", "alt", "--smoke"], 600)])
    wait([go("smoke_joint", ["--mode", "joint", "--smoke"], 600)])
    pre, tags = "smoke", ["smoke_alt", "smoke_joint"]
else:
    D = float(sys.argv[sys.argv.index("--full") + 1])
    train_min = max(5.0, D - 10)  # last 10 min for figures and zipping
    common = ["--iters", "300", "--batch", "8", "--deadline", str(train_min), "--neval", "500"]
    wait([go("alt_s0", ["--mode", "alt", *common], train_min * 60 + 300), go("joint_s0", ["--mode", "joint", *common], train_min * 60 + 300)])
    pre, tags = "main", [t for t in ("alt_s0", "joint_s0") if os.path.exists(f"logs/{t}.json")]
if tags:
    r = subprocess.run([py, "figures.py", pre, *tags], env=env, timeout=300); summary["figures"] = r.returncode
json.dump(summary, open("logs/driver_summary.json", "w"), indent=1)
print("summary", summary)
sys.exit(0 if all(v == 0 for v in summary.values()) else 1)
