"""
Kaggle CPU script kernel driver. Dataset w2v-text8-code (mounted under
/kaggle/input) holds the code (*.py), text8.zip, questions-words.txt,
wordsim353.tsv.

Stages, each with its own timeout, whole run under DEADLINE:
  1. copy code + data, build the corpus cache once (so 4 workers do not each
     tokenise 17M words)
  2. gradcheck (must pass)
  3. SMOKE: all four variants, 200k real tokens, all code paths incl. eval/figures
  4. FULL: four variants in parallel processes (one core each)
Outputs land in /kaggle/working (logs/, figures/, emb/, wandb/ offline runs).
"""
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
DEADLINE = 5.5 * 3600
WORK = "/kaggle/working"
CODE = os.path.join(WORK, "code")
os.makedirs(CODE, exist_ok=True)
src = os.path.dirname(glob.glob("/kaggle/input/**/w2v.py", recursive=True)[0])
for f in os.listdir(src):
    shutil.copy(os.path.join(src, f), CODE)
os.makedirs(os.path.join(CODE, "data"), exist_ok=True)
for f in ("questions-words.txt", "wordsim353.tsv"):
    shutil.copy(os.path.join(src, f), os.path.join(CODE, "data", f))
if os.path.exists(os.path.join(src, "text8.zip")):
    shutil.copy(os.path.join(src, "text8.zip"), os.path.join(CODE, "data", "text8.zip"))
else:  # kaggle auto-extracts uploaded zips
    import zipfile
    with zipfile.ZipFile(os.path.join(CODE, "data", "text8.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(src, "text8"), "text8")

env = dict(os.environ, W2V_OUT=WORK, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", WANDB_MODE="offline", PYTHONUNBUFFERED="1")
py = sys.executable


def run(cmd, timeout, tag):
    t = time.time()
    print(f"=== {tag}: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=CODE, env=env, timeout=timeout)
    print(f"=== {tag}: rc={r.returncode} {time.time() - t:.0f}s", flush=True)
    if r.returncode:
        raise SystemExit(f"{tag} failed")


subprocess.run([py, "-m", "pip", "install", "-q", "wandb"], check=False, timeout=300)
run([py, "-c", "import data; ids,c,w,_=data.load_corpus(); print(len(ids), len(w))"], 600, "corpus")
os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
run([py, "test_gradcheck.py"], 600, "gradcheck")
shutil.copytree(os.path.join(CODE, "figures"), os.path.join(WORK, "figures"), dirs_exist_ok=True)

VARIANTS = [("sg_ns", "sg", "ns"), ("cbow_ns", "cbow", "ns"), ("sg_hs", "sg", "hs"), ("cbow_hs", "cbow", "hs")]
for name, m, l in VARIANTS:                       # smoke: every code path, real data
    run([py, "train.py", "--name", f"smoke_{name}", "--model", m, "--loss", l, "--smoke",
         "--max-tokens", "200000", "--log-every", "50", "--deadline", "240"], 400, f"smoke {name}")

left = DEADLINE - (time.time() - T0)
procs = []
for name, m, l in VARIANTS:
    cmd = [py, "train.py", "--name", name, "--model", m, "--loss", l, "--epochs", "3",
           "--deadline", str(left - 600), "--log-every", "500"]
    procs.append((name, subprocess.Popen(cmd, cwd=CODE, env=env)))
for name, p in procs:
    try:
        p.wait(timeout=max(60, DEADLINE - (time.time() - T0)))
    except subprocess.TimeoutExpired:
        p.kill(); print(f"{name} killed at deadline", flush=True)
    print(f"{name} rc={p.returncode}", flush=True)
print(f"total {time.time() - T0:.0f}s")
