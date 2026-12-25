"""Driver for the notebook. --smoke: tiny REAL-data pass over every code path (AE, pixel DDPM, latent DDPM, compare). --full DEADLINE_MIN: the real experiment.
Full plan (Kaggle CPU, about 4 cores, BLAS 1 thread per process): AE train -> pixel DDPM and latent DDPM in PARALLEL (2 processes) -> compare.
Latent run gets 4x the steps of the pixel run (its step is about 15x cheaper in counted MACs); both log FD at shared checkpoints so equal-step and equal-time views both exist."""
import sys, time, subprocess, os
t0 = time.time(); PY = sys.executable
def run(args, timeout): print("RUN", args, flush=True); return subprocess.run([PY] + args.split(), timeout=timeout).returncode
def left(dl): return dl - (time.time() - t0) / 60
if sys.argv[1] == "--smoke":
    c = "--wandb" if os.environ.get("WANDB_MODE") != "disabled" else ""
    rc = [run(f"train_ae.py --smoke --steps 20 --tag smoke {c}", 300), run(f"train_diff.py --space pixel --smoke --steps 3 --eval_every 3 --n_final 4 --T 100 --bs 8 --tag smoke_pixel {c}", 300),
          run(f"train_diff.py --space latent --ae_tag smoke --smoke --steps 3 --eval_every 3 --n_final 4 --T 100 --bs 8 --tag smoke_latent {c}", 300),
          run("compare.py smoke_pixel smoke_latent smoke _smoke", 120)]
    print("smoke rcs", rc); sys.exit(int(any(rc)))
dl = float(sys.argv[2]); P_STEPS, L_STEPS, N = 800, 3200, 96
tiny = "--tiny" in sys.argv   # dry-run grid for plumbing checks only
if tiny: P_STEPS, L_STEPS, N = 6, 12, 8
ae_min = 12 if not tiny else 1
rc = run(f"train_ae.py --steps {1500 if not tiny else 20} --deadline {ae_min} --tag main --wandb", int(ae_min * 60 + 300)); assert rc == 0, "AE failed"
reserve = 45 if not tiny else 2  # minutes kept for sampling after the training deadline (pixel sampling dominates)
budget = max(5.0, left(dl) - reserve)
T = 250 if not tiny else 100; common = f"--bs 64 --T {T} --n_eval {N // 2} --n_final {N} --wandb" if not tiny else f"--bs 8 --T {T} --n_eval {N} --n_final {N} --wandb"
cmds = [f"train_diff.py --space pixel --steps {P_STEPS} --eval_every {max(1, P_STEPS // 2)} --deadline {budget:.1f} --tag pixel {common}",
        f"train_diff.py --space latent --ae_tag main --steps {L_STEPS} --eval_every {max(1, L_STEPS // 8)} --deadline {budget:.1f} --tag latent {common}"]
ps = []
for c in cmds:
    ps.append(subprocess.Popen([PY] + c.split()))
    if tiny: ps[-1].wait()  # tiny dry run: one process at a time
for p in ps:
    try: p.wait(timeout=max(60, left(dl) * 60 + 600))
    except subprocess.TimeoutExpired: p.kill(); print("killed", p.args)
print("diff rcs", [p.returncode for p in ps]); run("compare.py pixel latent main", 120)
