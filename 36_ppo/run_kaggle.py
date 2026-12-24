"""Job grid for the Kaggle CPU notebook. `--smoke`: every arm x env for 3 PPO iterations on the REAL envs (all code paths: rollout, GAE,
update, eval, wandb, json). `--full DEADLINE_MIN`: the whole grid, NPROC jobs in parallel, ordered by priority; no new job starts after
the deadline, each job has its own deadline and a hard subprocess timeout; a failed job is logged and skipped, never fatal."""
import json, os, subprocess, sys, time
t0 = time.time()
PY = sys.executable
os.makedirs("logs", exist_ok=True)
try:
    import gymnasium  # noqa
except ImportError:
    subprocess.run([PY, "-m", "pip", "install", "-q", "gymnasium"], timeout=600)
import gymnasium as gym
for e in ("CartPole-v1", "Pendulum-v1"): gym.make(e).reset(seed=0)  # fail loudly here, not 20 minutes in

CP = "--env CartPole-v1 --steps 200000 --deadline 12"
PD = "--env Pendulum-v1 --steps 400000 --deadline 18 --gamma 0.9 --lr 1e-3 --rew-scale 0.1 --obs-norm --log-std0 -0.5"
ARMS = {"clip0.2": "--mode clip --eps 0.2", "noclip": "--mode noclip", "kl": "--mode kl --dtarg 0.01 --beta 1.0",
        "clip0.1": "--mode clip --eps 0.1", "clip0.3": "--mode clip --eps 0.3", "klfixed": "--mode kl --kl-fixed --beta 1.0"}


def job(env, base, arm, seed, extra=""):
    return f"{env}-{arm}-s{seed}", f"{base} {ARMS[arm]} --seed {seed} --wandb {extra}".strip()


jobs = []  # priority order: the paper's three-way ablation first, then eps sweep and fixed KL
for seed in range(5):
    for arm in ("clip0.2", "noclip", "kl"): jobs.append(job("cartpole", CP, arm, seed))
for seed in range(5):
    for arm in ("clip0.2", "noclip", "kl"): jobs.append(job("pendulum", PD, arm, seed))
for seed in range(5):
    for arm in ("clip0.1", "clip0.3", "klfixed"): jobs.append(job("cartpole", CP, arm, seed))
for seed in range(3):
    for arm in ("clip0.1", "clip0.3", "klfixed"): jobs.append(job("pendulum", PD, arm, seed))

if os.environ.get("DRIVER_TEST"):  # exercise the scheduler + figures on 6 tiny jobs (local check only)
    jobs = [(t, a.replace("--steps 200000", "--steps 8192").replace("--steps 400000", "--steps 8192")) for t, a in jobs[:3] + jobs[15:18]]

if "--smoke" in sys.argv:
    bad = 0
    for env, base in (("cartpole", "--env CartPole-v1"), ("pendulum", "--env Pendulum-v1 --gamma 0.9 --lr 1e-3 --rew-scale 0.1 --obs-norm --log-std0 -0.5")):
        for arm, flags in ARMS.items():
            r = subprocess.run(f"{PY} train.py {base} {flags} --smoke --wandb --deadline 3 --tag smoke-{env}-{arm}", shell=True, timeout=300)
            bad += r.returncode != 0; print("smoke", env, arm, "rc", r.returncode, flush=True)
    sys.exit(1 if bad else 0)

dl = float(sys.argv[sys.argv.index("--full") + 1]) * 60 if "--full" in sys.argv else 3600
nproc = int(os.environ.get("NPROC", min(4, os.cpu_count() or 2)))
env_vars = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
print(f"{len(jobs)} jobs, {nproc} parallel, deadline {dl / 60:.0f} min", flush=True)
running, queue, status = [], list(jobs), {}
while queue or running:
    for tag, p, t_start in running[:]:
        rc = p.poll()
        if rc is None and time.time() - t_start > 25 * 60: p.kill(); rc = -9  # hard cap per job, well above its own --deadline
        if rc is not None:
            running.remove((tag, p, t_start)); status[tag] = dict(rc=rc, min=round((time.time() - t_start) / 60, 1))
            print("finished", tag, status[tag], "| %d done, %d running, %d queued" % (len(status), len(running), len(queue)), flush=True)
    while queue and len(running) < nproc and time.time() - t0 < dl - 20 * 60:  # leave room for the last job to finish
        tag, args = queue.pop(0)
        p = subprocess.Popen(f"{PY} train.py {args} --tag {tag} > logs/{tag}.log 2>&1", shell=True, env=env_vars); running.append((tag, p, time.time()))
    if time.time() - t0 >= dl - 20 * 60 and queue:
        print("deadline reached, dropping", len(queue), "queued jobs:", [q[0] for q in queue][:6], "...", flush=True); queue = []
    time.sleep(2)
json.dump(status, open("logs/driver_summary.json", "w"), indent=1)
ok = sum(v["rc"] == 0 for v in status.values()); print(f"{ok}/{len(status)} jobs ok in {(time.time() - t0) / 60:.1f} min", flush=True)
for cmd in ("figures.py",):
    try: subprocess.run([PY, cmd], timeout=300)
    except Exception as ex: print("figures failed:", ex)
sys.exit(0 if ok else 1)
