"""Driver used by the Kaggle notebook: runs the main run and the no-NSP ablation side by side (2 BLAS threads each), then plots.
usage: python pipeline.py smoke | python pipeline.py full DEADLINE_MIN [steps [extra train.py args, e.g. --lr 3e-4]]"""
import sys, os, subprocess, time
mode = sys.argv[1]; t0 = time.time(); env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"}
here = os.path.dirname(os.path.abspath(__file__)); py = sys.executable
if mode == "smoke": out, extra, tmo = "logs_smoke", ["--smoke"], 600
else: dl = float(sys.argv[2]); steps = sys.argv[3] if len(sys.argv) > 3 else "3000"; out, extra, tmo = "logs", ["--steps", steps, "--deadline", str(dl), *sys.argv[4:]], dl * 60 + 300
os.makedirs(out, exist_ok=True)
import data; [data.fetch(s, "data") for s in ("train", "validation")]  # download once here so the two runs do not race on the cache file
runs = [("main", []), ("noNSP", ["--no-nsp"])]; ps = [subprocess.Popen([py, "train.py", "--name", n, "--wandb", "--out", out, *f, *extra], env=env, stdout=open(f"{out}/train_{n}.log", "w"), stderr=subprocess.STDOUT) for n, f in runs]
rc = []
for p in ps:
    try: rc.append(p.wait(timeout=max(30, tmo - (time.time() - t0))))
    except subprocess.TimeoutExpired: p.kill(); rc.append(-9)
print("train rc", rc, f"{(time.time() - t0) / 60:.1f} min", flush=True)
for n, _ in runs: print(f"--- tail {n}"); print("".join(open(f"{out}/train_{n}.log").readlines()[-4:]), flush=True)
if mode == "smoke":
    names = [n + "_smoke" for n, _ in runs]; os.makedirs("figures_smoke", exist_ok=True)
    assert subprocess.run([py, "plot.py", out, "figures_smoke", *names]).returncode == 0, "plot failed"
else:
    names = [n for n, _ in runs]; os.makedirs("figures", exist_ok=True); subprocess.run([py, "plot.py", out, "figures", *names])
import shutil
if mode != "smoke" and os.path.isdir("wandb"): shutil.copytree("wandb", "logs/wandb", dirs_exist_ok=True)  # offline runs ride along in out.zip so they can be `wandb sync`ed from the Mac later
sys.exit(0 if all(r == 0 for r in rc) else 1)
