"""Kaggle driver. --smoke: download ~60 REAL LJSpeech clips, tiny train through every code path (wandb, eval, free-run, snapshots), figures + Griffin-Lim wavs.
--full DEADLINE_MIN: download the short-utterance subset, then train the paper's location-sensitive attention and the no-location ablation IN PARALLEL (2 procs, 1 BLAS thread each), figures.
Every stage has a timeout and the whole run ends by the deadline (train.py checks it inside the batch loop)."""
import sys, os, subprocess, time, shutil
PY = sys.executable; t0 = time.time(); env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_CONSOLE="off")
def run(cmd, timeout, e=None):
    print("RUN", cmd, flush=True); r = subprocess.run(cmd, shell=True, timeout=timeout, env=e or env); print("rc", r.returncode, f"{time.time() - t0:.0f}s", flush=True); return r.returncode
if sys.argv[1] == "--smoke":
    assert run(f"{PY} prep_data.py --limit 60 --deadline 600 --out data/smoke.npz", 900) == 0
    assert run(f"{PY} train.py --smoke --data data/smoke.npz --steps 12 --eval_every 4 --wandb --deadline 5", 600) == 0
    assert run(f"{PY} figures.py", 300, dict(env, TAGS="_smoke")) == 0
    assert os.path.exists("logs/train_smoke.json") and os.path.exists("figures/alignment_final.png"); print("SMOKE OK")
else:
    total = float(sys.argv[2]); prep_min = min(25.0, total * 0.25)
    if run(f"{PY} prep_data.py --deadline {int(prep_min * 60)} --out data/lj_short.npz", int(prep_min * 60 + 120)) != 0: sys.exit("data download failed")
    left = total - (time.time() - t0) / 60 - 8; print(f"training budget {left:.0f} min", flush=True)
    ps = [subprocess.Popen(f"{PY} train.py --steps 100000 --deadline {left:.1f} --eval_every 200 --wandb --tag '{tag}' {extra} > logs/run{tag or '_main'}.log 2>&1", shell=True, env=env)
          for tag, extra in (("", ""), ("_noloc", "--no_loc"))]
    for p in ps:
        try: p.wait(timeout=max(60, (left + 5) * 60 - (time.time() - t0) + prep_min * 60))
        except subprocess.TimeoutExpired: p.kill(); print("killed a run at its timeout", flush=True)
    run(f"{PY} figures.py", 600, dict(env, TAGS=",_noloc"))  # TAGS "" = main run, "_noloc" = ablation
    print("DONE", f"{(time.time() - t0) / 60:.1f} min")
