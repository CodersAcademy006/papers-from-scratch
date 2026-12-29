"""Kaggle CPU script kernel for eval_features.py: clone the branch, smoke, then the full run. Outputs in /kaggle/working."""
import subprocess, sys

BRANCH = "paper/27-dcgan-features"
REPO = "/tmp/repo"


def sh(cmd, limit_s, cwd=None):
    print("RUN", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, timeout=limit_s, cwd=cwd)


sh(["git", "clone", "--depth", "1", "--branch", BRANCH, "https://github.com/CodersAcademy006/papers-from-scratch.git", REPO], 600)
sh(["git", "rev-parse", "HEAD"], 60, REPO)
try: sh([sys.executable, "-m", "pip", "install", "-q", "wandb"], 300); wb = ["--wandb"]
except Exception as e: print("wandb unavailable:", e); wb = []
script = [sys.executable, "-u", f"{REPO}/27_dcgan/eval_features.py"] + wb
sh(script + ["--smoke", "--out", "/kaggle/working/smoke", "--deadline", "15"], 16 * 60)
sh(script + ["--out", "/kaggle/working/full", "--deadline", "300"], 302 * 60)
