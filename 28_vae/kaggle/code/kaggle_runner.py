"""Kaggle CPU runner for 28_vae. JOB is injected by the kernel stub (A, B or C).
Stage 0: pip install wandb (offline mode, synced later from the Mac).
Stage 1: smoke on the real data path through every script of this job.
Stage 2: full jobs, each with a subprocess timeout; whole run has a deadline."""
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
DEADLINE = 8.0 * 3600
WORK = "/kaggle/working/28_vae"
shutil.copytree("/kaggle/input/vae28-code", WORK, dirs_exist_ok=True)
os.chdir(WORK)
env = dict(os.environ, WANDB_MODE="offline", WANDB_DIR=WORK, PYTHONUNBUFFERED="1")
EPOCHS, DL = "60", "5400"

JOBS = {
    "A": [["run_fig2.py", "--nzs", "3", "5", "10", "--epochs", EPOCHS, "--lr", "0.01", "--deadline-sec", DL]],
    "B": [["run_fig2.py", "--nzs", "20", "200", "--epochs", EPOCHS, "--lr", "0.01", "--deadline-sec", DL],
          ["train.py", "--nz", "20", "--binarize", "--epochs", EPOCHS, "--lr", "0.01", "--deadline-sec", DL]],
    "C": [["manifold.py", "--epochs", EPOCHS],
          ["marginal_ll.py", "--epochs", EPOCHS, "--n-eval", "200"]],
}
SMOKE = {
    "A": [["train.py", "--smoke", "--nz", "3", "--lr", "0.01"]],
    "B": [["train.py", "--smoke", "--nz", "200", "--lr", "0.01"],
          ["train.py", "--smoke", "--nz", "20", "--binarize", "--lr", "0.01"]],
    "C": [["manifold.py", "--smoke"], ["marginal_ll.py", "--smoke"]],
}


def run(cmd, timeout):
    print(f"\n=== [{time.time() - T0:7.0f}s] python {' '.join(cmd)}", flush=True)
    r = subprocess.run([sys.executable] + cmd, env=env, timeout=timeout)
    print(f"=== exit {r.returncode}", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED: {cmd}")


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wandb"], check=False, timeout=600)
for c in SMOKE[JOB]:
    run(c, 600)
print("SMOKE OK", flush=True)
for c in JOBS[JOB]:
    if time.time() - T0 > DEADLINE:
        print("deadline: skipping", c)
        continue
    run(c, 4 * 3600)
print(f"ALL DONE in {time.time() - T0:.0f}s")
