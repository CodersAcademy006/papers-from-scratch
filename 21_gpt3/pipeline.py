"""Driver used by the Kaggle notebook (and for the local smoke): data prep once, then the ladder as a pool of single-thread train.py jobs (longest first), then fit.py.
usage: python pipeline.py smoke | smokeq (the 3 small sizes, for the Kaggle notebook where 14 smoke jobs would not fit the stage timeout) | python pipeline.py full DEADLINE_MIN [steps]
Jobs: 5 sizes x {alt, dense} seed 0 (the ladder + the banded-vs-dense comparison) + seeds 1,2 of alt for the two smallest sizes (seed noise for the fit's uncertainty).
Every job gets the minutes left until the global deadline minus a margin, so nothing outlives the deadline; train.py checks it INSIDE its loop and flags stopped_early."""
import sys, os, subprocess, time, shutil, itertools
mode = sys.argv[1]; q = mode == "smokeq"; mode = "smoke" if q else mode; t0 = time.time(); py = sys.executable; nw = min(4, os.cpu_count() or 1)
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
if mode == "smoke": out, fig, extra, total = "logs_smoke", "figures_smoke", ["--smoke"], (8.0 if q else 12.0)
else: total = float(sys.argv[2]); out, fig = "logs", "figures"; extra = ["--steps", sys.argv[3] if len(sys.argv) > 3 else "2000"]
os.makedirs(out, exist_ok=True)
assert subprocess.run([py, "data.py", "data", "768", out], timeout=900, env=env).returncode == 0, "data prep failed"
cost = dict(l=36, m=14, s=8, xs=4, xxs=2); jobs = [(sz, at, 0) for sz in cost for at in ("alt", "dense")] + [(sz, "alt", sd) for sz in ("xxs", "xs") for sd in (1, 2)]
if q: jobs = [j for j in jobs if j[0] in ("xxs", "xs", "s")]
jobs.sort(key=lambda j: -cost[j[0]]); running = []; rc = {}; end = t0 + total * 60
def launch(j):
    sz, at, sd = j; left = (end - time.time()) / 60 - 4  # margin for fit + zip
    name = f"{sz}_{at}_s{sd}"; cmd = [py, "train.py", "--size", sz, "--attn", at, "--seed", str(sd), "--wandb", "--out", out, "--deadline", f"{max(left, 5):.1f}", *extra]
    if mode == "smoke": cmd += ["--deadline", "8"]
    print(f"[{(time.time() - t0) / 60:.1f} min] launch {name}", flush=True); return name, subprocess.Popen(cmd, env=env, stdout=open(f"{out}/train_{name}.log", "w"), stderr=subprocess.STDOUT)
while jobs or running:
    while jobs and len(running) < nw: running.append(launch(jobs.pop(0)))
    for n, p in list(running):
        r = p.poll()
        if r is not None: rc[n] = r; running.remove((n, p)); print(f"[{(time.time() - t0) / 60:.1f} min] done {n} rc {r}", flush=True)
        elif time.time() > end + 120: p.kill(); rc[n] = -9; running.remove((n, p)); print(f"killed {n} past the global deadline", flush=True)
    time.sleep(2)
print("rc", rc, f"{(time.time() - t0) / 60:.1f} min", flush=True)
for n in sorted(rc): print(f"--- tail {n}"); print("".join(open(f"{out}/train_{n}.log").readlines()[-2:])[:600], flush=True)
fa = [py, "fit.py", out, fig, *(["--suffix", "_smoke"] if mode == "smoke" else []), "--wandb"]
r = subprocess.run(fa, timeout=900, env=env).returncode; print("fit rc", r)
if mode != "smoke" and os.path.isdir("wandb"): shutil.copytree("wandb", "logs/wandb", dirs_exist_ok=True)  # offline runs ride along in out.zip so they can be `wandb sync`ed from the Mac later
sys.exit(0 if all(v == 0 for v in rc.values()) and r == 0 else 1)
