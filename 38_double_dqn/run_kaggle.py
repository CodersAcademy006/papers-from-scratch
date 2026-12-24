"""Kaggle driver. --smoke: 4 tiny REAL-env runs (2 envs x 2 algos, all code paths). --full MIN: 8 seeds x 2 algos x 2 envs at 100k steps,
4 parallel single-thread jobs, per-job deadline + hard kill, no new job in the last 8 min, then figures.py."""
import subprocess, sys, time, os, json
T0 = time.time(); envs = ["CartPole-v1", "Acrobot-v1"]; algos = ["dqn", "ddqn"]
env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
smoke = sys.argv[1] == "--smoke"; total = 0 if smoke else int(sys.argv[2])
jobs = [(e, al, s) for s in range(1 if smoke else 8) for e in envs for al in algos]
procs, summ = [], []
def cmd(e, al, s):
    tag = f"{e.split('-')[0].lower()}-{al}-s{s}"
    return tag, [sys.executable, "train.py", "--env", e, "--algo", al, "--seed", str(s), "--tag", tag] + (["--smoke"] if smoke else ["--steps", "100000", "--deadline", "9"])
while jobs or procs:
    for p in [p for p in procs if p[0].poll() is not None or time.time() - p[2] > 14 * 60]:
        if p[0].poll() is None: p[0].kill()
        summ.append(dict(tag=p[1], rc=p[0].returncode, min=round((time.time() - p[2]) / 60, 1))); procs.remove(p)
    while jobs and len(procs) < 4 and (smoke or time.time() - T0 < (total - 8) * 60):
        tag, c = cmd(*jobs.pop(0)); procs.append((subprocess.Popen(c, stdout=open(f"logs/{tag}.log", "w"), stderr=subprocess.STDOUT, env=env), tag, time.time()))
    if not smoke and time.time() - T0 >= (total - 8) * 60: jobs = []
    time.sleep(2)
json.dump(summ, open("logs/driver_summary.json", "w"), indent=1); print(summ)
bad = [s for s in summ if s["rc"] != 0]
if smoke: sys.exit(1 if bad else 0)
subprocess.run([sys.executable, "figures.py"])
