"""
Kaggle CPU script kernel entry. Everything heavy runs here, not on the Mac.
Stages (each with its own timeout; whole run has a deadline). Smoke stages run first:
  1 smoke run_experiments (all code paths, tiny)  2 smoke compare_subword_nmt
  3 tests  4 compare de/en full  5 full run_experiments
Outputs -> /kaggle/working/out (logs, figures, offline wandb dir to sync later).
"""
import glob
import os
import shutil
import subprocess
import sys
import time

SRC = glob.glob("/kaggle/input/*/bpe.py")[0]
SRC = os.path.dirname(SRC)
W = "/kaggle/working/w"
OUT = "/kaggle/working/out"
os.makedirs(W + "/data", exist_ok=True)
for f in os.listdir(SRC):
    if f.endswith(".py"):
        shutil.copy(os.path.join(SRC, f), W)
for lg in ("de", "en"):
    shutil.copy(os.path.join(SRC, lg + ".txt"), W + "/data/" + lg + ".txt")
t0 = time.time()
DEADLINE = 7 * 3600
env = dict(os.environ, WANDB_MODE="offline", WANDB_DIR=OUT, PYTHONUNBUFFERED="1")
os.makedirs(OUT, exist_ok=True)
logf = open(OUT + "/kaggle_stdout.log", "a")


def run(cmd, timeout):
    left = DEADLINE - (time.time() - t0)
    print(f"\n=== {cmd} (timeout {min(timeout, left):.0f}s)", flush=True)
    logf.write(f"\n=== {cmd}\n"); logf.flush()
    try:
        r = subprocess.run(cmd, shell=True, cwd=W, env=env, timeout=min(timeout, left),
                           stdout=logf, stderr=subprocess.STDOUT)
        print("exit", r.returncode, flush=True)
        return r.returncode
    except subprocess.TimeoutExpired:
        print("TIMEOUT", flush=True)
        return -9


def save():
    for sub in ("logs", "figures"):
        if os.path.isdir(W + "/" + sub):
            shutil.copytree(W + "/" + sub, OUT + "/" + sub, dirs_exist_ok=True)


py = sys.executable
run(f"{py} -m pip install -q subword-nmt wandb", 600)
rc = run(f"{py} run_experiments.py --smoke", 600)
rc |= run(f"{py} compare_subword_nmt.py de 3000 200", 300)
if rc != 0:
    print("SMOKE FAILED, not starting full runs", flush=True)
    save(); sys.exit(1)
run(f"{py} test_bpe.py", 1800)
save()
run(f"{py} compare_subword_nmt.py de 200000 10000", 3 * 3600)
run(f"{py} compare_subword_nmt.py en 200000 10000", 3 * 3600)
save()
run(f"{py} run_experiments.py --deadline-min 180", 4 * 3600)
save()
print(f"all done {time.time() - t0:.0f}s", flush=True)
