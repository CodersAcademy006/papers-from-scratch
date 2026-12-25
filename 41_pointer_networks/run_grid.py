"""Run the grid task x head x seed with a job scheduler and a global deadline (minutes). A job only starts if it can finish before the deadline,
every job gets --deadline for the remaining time (checked inside the train loop) plus a hard kill. Failed jobs are skipped and reported.
usage: python run_grid.py --tag local --steps 6000 --seeds 1 --parallel 2 --deadline 40 [--tasks hull,sort,tsp] [--wandb]"""
import argparse, subprocess, sys, time, json
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="local"); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--parallel", type=int, default=2); ap.add_argument("--deadline", type=float, default=1e9); ap.add_argument("--tasks", default="hull,sort,tsp")
ap.add_argument("--modes", default="ptr,att,plain"); ap.add_argument("--job_min", type=float, default=30, help="expected max minutes of one job (a job starts only if this fits)")
ap.add_argument("--eval_n", type=int, default=200); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--wandb", action="store_true"); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); t0 = time.time(); left = lambda: a.deadline - (time.time() - t0) / 60
jobs = [(t, m, s) for s in range(a.seeds) for t in a.tasks.split(",") for m in a.modes.split(",")]  # seed-major: a cut deadline drops the last seeds first
running, done, failed, skipped = [], [], [], []
while jobs or running:
    for pr, j, st in running[:]:
        if pr.poll() is not None: running.remove((pr, j, st)); (done if pr.returncode == 0 else failed).append(j); print("finished", j, "rc", pr.returncode, flush=True)
        elif (time.time() - st) / 60 > a.job_min + 2 or left() < -2: pr.kill(); running.remove((pr, j, st)); failed.append(j); print("killed", j, flush=True)
    while jobs and len(running) < a.parallel and left() > 1:
        t, m, s = jobs.pop(0)
        cmd = [sys.executable, "train.py", "--task", t, "--mode", m, "--seed", str(s), "--steps", str(a.steps), "--tag", a.tag, "--eval_n", str(a.eval_n), "--eval_every", str(a.eval_every),
               "--deadline", str(max(0.5, left() - 0.5))] + (["--wandb"] if a.wandb else []) + (["--smoke"] if a.smoke else [])
        running.append((subprocess.Popen(cmd), (t, m, s), time.time())); print("started", (t, m, s), "left %.1f min" % left(), flush=True)
    if not running and jobs and left() <= 1: skipped = list(jobs); jobs = []
    time.sleep(1)
json.dump(dict(done=done, failed=failed, skipped=skipped, minutes=(time.time() - t0) / 60), open(f"logs/{a.tag}_grid_summary.json", "w")); print("grid", dict(done=len(done), failed=failed, skipped=skipped))
if done and not a.smoke: print("figures rc", subprocess.run([sys.executable, "figures.py", a.tag], timeout=600).returncode)  # one command in the notebook runs everything
sys.exit(1 if failed and not done else 0)
