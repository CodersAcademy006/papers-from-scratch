"""
Launcher used by the self-contained Kaggle notebook (tools/make_notebook.py).

  python run_stage.py gradcheck          # prep data, then test_gradcheck.py
  python run_stage.py smoke              # all 4 variants, 200k REAL text8 tokens, every code path
  python run_stage.py full MINUTES       # 4 variants in parallel (one core each), 3 epochs, stop by MINUTES

Files sit flat next to this script; questions-words.txt and wordsim353.tsv are
embedded in the notebook, text8.zip is downloaded (mirror fallback, timeouts).
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TEXT8_BYTES = 31344016
MIRRORS = ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"]
VARIANTS = [("sg_ns", "sg", "ns"), ("cbow_ns", "cbow", "ns"), ("sg_hs", "sg", "hs"), ("cbow_hs", "cbow", "hs")]
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")


def prep():
    os.makedirs(DATA, exist_ok=True)
    for f in ("questions-words.txt", "wordsim353.tsv"):
        if not os.path.exists(os.path.join(DATA, f)):
            shutil.copy(os.path.join(HERE, f), os.path.join(DATA, f))
    z = os.path.join(DATA, "text8.zip")
    if os.path.exists(z) and os.path.getsize(z) == TEXT8_BYTES:
        return
    for url in MIRRORS:
        try:
            print("downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=120) as r, open(z, "wb") as f:
                t = time.time()
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    if time.time() - t > 600:
                        raise TimeoutError("download over 600 s")
            if os.path.getsize(z) == TEXT8_BYTES:
                print("text8.zip ok", TEXT8_BYTES, flush=True)
                return
            print("size mismatch", os.path.getsize(z), flush=True)
        except Exception as e:
            print("urllib failed:", url, repr(e), "-> trying curl", flush=True)
            try:
                subprocess.run(["curl", "-sL", "-f", "-m", "600", "-o", z, url], check=True, timeout=650)
                if os.path.getsize(z) == TEXT8_BYTES:
                    print("text8.zip ok via curl", flush=True)
                    return
            except Exception as e2:
                print("mirror failed:", url, repr(e2), flush=True)
    raise SystemExit("could not download text8.zip from any mirror")


def train_cmd(name, m, l, extra):
    return [sys.executable, "train.py", "--name", name, "--model", m, "--loss", l] + extra


def main():
    stage = sys.argv[1]
    os.chdir(HERE)
    prep()
    if stage == "gradcheck":
        subprocess.run([sys.executable, "-c", "import data; ids,c,w,_=data.load_corpus(); print('corpus', len(ids), len(w))"],
                       check=True, timeout=600)
        subprocess.run([sys.executable, "test_gradcheck.py"], check=True, timeout=900)
    elif stage == "smoke":
        for name, m, l in VARIANTS:
            subprocess.run(train_cmd(f"smoke_{name}", m, l, ["--smoke", "--max-tokens", "200000", "--log-every", "50",
                                                             "--deadline", "150"]), check=True, env=ENV, timeout=400)
    elif stage == "full":
        budget = float(sys.argv[2]) * 60 - 240          # leave time for final eval, wandb sync, zip
        procs = [(n, subprocess.Popen(train_cmd(n, m, l, ["--epochs", "3", "--log-every", "500",
                                                           "--deadline", str(int(budget))]), env=ENV))
                 for n, m, l in VARIANTS]
        for n, p in procs:
            try:
                p.wait(timeout=budget + 400)
            except subprocess.TimeoutExpired:
                p.kill(); print(n, "killed at hard timeout", flush=True)
            print(n, "rc", p.returncode, flush=True)
    else:
        raise SystemExit("stage: gradcheck | smoke | full MINUTES")


if __name__ == "__main__":
    main()
