"""Job grid driver (Kaggle CPU notebook and local runs).
--smoke: every algo x env for ~4000 steps on the REAL envs through the real code path (shared memory, workers, wandb, json, final eval).
--full DEADLINE_MIN: phase 1 speedup runs (A3C and A2C at 1/2/4 workers, stop at the score threshold) run ONE AT A TIME so wall-clock is not
polluted by neighbours; phase 2 ablations (n-step 1/5/20, entropy 0/0.01/0.05, fixed step budget) run NPAR jobs at a time with 2 workers each.
Order is by priority: CartPole speedup, CartPole ablation, Acrobot speedup, Acrobot ablation. No job starts unless it fits before the deadline
(checked in the scheduling loop every second); every job has its own --deadline and a hard kill; a failed job is logged and skipped.
Flags: --seeds N (per arm), --acro-seeds N (Acrobot override), --jobdl MIN (override per-job deadline), --only speedup,ablation, --envs cartpole,acrobot, --tiny (3000-step jobs to test the driver itself), --prefix P (tag prefix)."""
import json, os, subprocess, sys, time
t0 = time.time(); PY = sys.executable; os.makedirs("logs", exist_ok=True)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
ASEEDS = int(arg("--acro-seeds", arg("--seeds", 5)))
SEEDS, ENVS, PRE, TINY = int(arg("--seeds", 5)), arg("--envs", "cartpole,acrobot").split(","), arg("--prefix", ""), "--tiny" in sys.argv
JOBDL, ONLY = float(arg("--jobdl", 0)), arg("--only", "speedup,ablation").split(",")
try: import gymnasium  # noqa
except ImportError: subprocess.run([PY, "-m", "pip", "install", "-q", "gymnasium"], timeout=600)
import gymnasium as gym
for e in ("CartPole-v1", "Acrobot-v1"): gym.make(e).reset(seed=0)  # fail loudly now, not 20 minutes in

# env: (gym id, base flags, speedup max-steps/deadline-min/stop-at, ablation steps/deadline-min)
CFG = {"cartpole": ("CartPole-v1", "", 200000, 1.5, 195, 150000, 1.5),
       "acrobot": ("Acrobot-v1", "--pi-gain 1.0", 1500000, 3.0, -100, 1000000, 3.0)}


def jobs_for(env, seeds):
    gid, base, sms, sdl, thr, ams, adl = CFG[env]; sp, ab = [], []
    if TINY: sms, sdl, ams, adl = 3000, 0.3, 3000, 0.3
    if JOBDL: sdl = adl = JOBDL
    for s in range(seeds):
        for w in (1, 2, 4):
            for algo in ("a3c", "a2c"):
                sp.append((f"{PRE}{env}-{algo}-w{w}-n5-b0.01-s{s}", f"--env {gid} {base} --algo {algo} --workers {w} --nstep 5 --beta 0.01 --seed {s} --max-steps {sms} --stop-at {thr} --deadline {sdl}", sdl))
        for n, b in ((1, 0.01), (5, 0.01), (20, 0.01), (5, 0.0), (5, 0.05)):
            ab.append((f"{PRE}{env}-abl-a3c-w2-n{n}-b{b}-s{s}", f"--env {gid} {base} --algo a3c --workers 2 --nstep {n} --beta {b} --seed {s} --max-steps {ams} --deadline {adl}", adl))
    return sp, ab


if "--smoke" in sys.argv:
    bad = 0
    for env in ("cartpole", "acrobot"):
        for algo in ("a3c", "a2c"):
            gid, base = CFG[env][:2]
            r = subprocess.run(f"{PY} train.py --env {gid} {base} --algo {algo} --workers 2 --smoke --wandb --tag smoke-{env}-{algo}", shell=True, timeout=300)
            bad += r.returncode != 0; print("smoke", env, algo, "rc", r.returncode, flush=True)
    sys.exit(1 if bad else 0)

dl = float(arg("--full", 60)) * 60
env_vars = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
NPAR = max(1, min(2, (os.cpu_count() or 4) // 2)); status = {}
phases = []  # (name, jobs, parallelism)
for env in ENVS:
    sp, ab = jobs_for(env, ASEEDS if env == "acrobot" else SEEDS); phases += [(f"{env}-{n}", q, k) for n, q, k in (("speedup", sp, 1), ("ablation", ab, NPAR)) if n in ONLY]
print(f"{sum(len(p[1]) for p in phases)} jobs, deadline {dl / 60:.0f} min, ablation parallelism {NPAR}", flush=True)


def run_phase(name, queue, par):
    running = []
    while queue or running:
        for tag, p, ts, jdl in running[:]:
            rc = p.poll()
            if rc is None and time.time() - ts > jdl * 60 + 120: p.kill(); rc = -9  # hard cap above the job's own deadline
            if rc is not None:
                running.remove((tag, p, ts, jdl)); status[tag] = dict(rc=rc, min=round((time.time() - ts) / 60, 1))
                print("finished", tag, status[tag], "| %d done, %d running, %d queued" % (len(status), len(running), len(queue)), flush=True)
        while queue and len(running) < par:
            tag, args, jdl = queue[0]
            if time.time() - t0 + (jdl + 1.5) * 60 > dl:  # would not finish before the notebook deadline: drop everything left in this phase
                print(f"deadline: dropping {len(queue)} queued jobs of {name}, first {queue[0][0]}", flush=True); queue = []; break
            queue.pop(0); p = subprocess.Popen(f"{PY} train.py {args} --wandb --tag {tag} > logs/{tag}.log 2>&1", shell=True, env=env_vars)
            running.append((tag, p, time.time(), jdl))
        time.sleep(1)


for name, queue, par in phases:
    run_phase(name, list(queue), par); json.dump(status, open(f"logs/{PRE}driver_summary.json", "w"), indent=1)  # saved after every phase
ok = sum(v["rc"] == 0 for v in status.values()); print(f"{ok}/{len(status)} jobs ok in {(time.time() - t0) / 60:.1f} min", flush=True)
try: subprocess.run([PY, "figures.py", PRE], timeout=300)
except Exception as ex: print("figures failed:", ex)
sys.exit(0 if ok else 1)
