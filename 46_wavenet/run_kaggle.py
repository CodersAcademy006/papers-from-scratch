"""Driver for the Kaggle CPU notebook (also runs locally).
  python run_kaggle.py --smoke                 tiny real-data pass over every code path (3 arms, fast/slow check, figures, wavs)
  python run_kaggle.py --full MINUTES [--steps N] [--seeds K] [--parallel J]
Rounds of J parallel jobs (J<=cores, 1 BLAS thread each); a job gets min(round budget, time left) as --deadline_min so a slow machine ends early and still saves."""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--full", type=float, default=0)
ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--parallel", type=int, default=3)
ap.add_argument("--prefix", default=""); ap.add_argument("--clips", type=int, default=2000)
a = ap.parse_args()
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_CONSOLE="off")
env.setdefault("WANDB_MODE", "offline")
py = sys.executable
T0 = time.time()


def sh(cmd, timeout):
    print("RUN", cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=HERE, env=env, timeout=timeout).returncode


if a.smoke:
    rc = 0
    for arm in ("dilated2", "dilated1", "undilated"):
        rc |= sh(f"{py} train.py --arm {arm} --steps 6 --log_every 2 --eval_every 3 --eval_batches 1 --B 1 --T 1100 --clips 40 --tag smoke-{arm}-s0", 300)
    rc |= sh(f"{py} figures.py --prefix smoke- --clips 40 --gen_seconds 0.25 --slow_n 60", 300)
    sys.exit(rc)

total = a.full * 60
jobs = [(arm, s) for s in range(a.seeds) for arm in ("dilated2", "undilated", "dilated1")]
rounds = [jobs[i:i + a.parallel] for i in range(0, len(jobs), a.parallel)]
for i, rd in enumerate(rounds):
    left_min = (total - (time.time() - T0)) / 60 - 8          # keep 8 min for figures/gen
    if left_min < 3: print("out of time, skipping remaining rounds", flush=True); break
    budget = left_min / (len(rounds) - i)
    procs = [subprocess.Popen([py, "train.py", "--arm", arm, "--seed", str(s), "--steps", str(a.steps), "--clips", str(a.clips), "--deadline_min", f"{budget:.1f}"], cwd=HERE, env=env) for arm, s in rd]
    end = time.time() + budget * 60 + 900   # margin for the full held-out eval after the deadline
    for p in procs:
        try: print("job exit code", p.wait(timeout=max(1, end - time.time())), flush=True)
        except subprocess.TimeoutExpired: p.kill(); print("killed a job", flush=True)
rc = sh(f"{py} figures.py --gen_seconds 2 --clips {a.clips}", 1800)
print("driver done %.1f min" % ((time.time() - T0) / 60), flush=True)
sys.exit(rc)
