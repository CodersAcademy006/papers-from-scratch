"""Driver. --smoke: tiny REAL-data pass over every code path (pretrain, downstream with fine-tune, plots). --full DEADLINE_MIN: the real experiment.
Full plan (all subprocesses single-threaded, each with a timeout, whole run has a deadline):
  1. pretrain main (alpha=0.1) and pretrain nodiv (alpha=0, the diversity-loss ablation) in parallel, 2500 steps, deadline 55% of budget
  2. downstream: 3 processes (one per label-sampling seed) on the main checkpoint (probe + fine-tune, ns 2/5/10/25) + 1 probe-only process on the nodiv checkpoint
  3. plots + tables."""
import subprocess, sys, time, os, json
PY = sys.executable; T0 = time.time(); env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_CONSOLE="off")
def left(D): return D - (time.time() - T0) / 60
def run_par(cmds, timeout_s):
    ps = [subprocess.Popen(c, shell=True, env=env) for c in cmds]; end = time.time() + timeout_s; rc = []
    for p in ps:
        try: rc.append(p.wait(max(1, end - time.time())))
        except subprocess.TimeoutExpired: p.kill(); rc.append(-9)
    print("rc", rc, flush=True); return rc
if "--smoke" in sys.argv:
    wb = "--wandb" if os.environ.get("WANDB_MODE") or os.environ.get("WANDB_API_KEY") else ""
    for c in [f"{PY} pretrain.py --name smoke --smoke {wb}", f"{PY} downstream.py --ckpt ckpt/smoke.npz --name down_smoke --smoke {wb}", f"{PY} plot.py smoke down_smoke smoke"]:
        print("RUN", c, flush=True); subprocess.run(c, shell=True, env=env, check=True, timeout=600)
    sys.exit(0)
D = float(sys.argv[sys.argv.index("--full") + 1]); wb = "--wandb" + (" --smoke" if "--tiny" in sys.argv else "")  # --tiny: dry-run the whole full path on the smoke settings
pre = lambda name, alpha: f"{PY} pretrain.py --name {name} --steps 2500 --alpha {alpha} --warm 150 --tau_decay 0.999 --eval_every 250 --deadline {0.55 * D:.0f} {wb}"
run_par([pre("pre_main", 0.1), pre("pre_nodiv", 0.0)], int(0.55 * D * 60 + 300))
dm = lambda s: f"{PY} downstream.py --ckpt ckpt/pre_main.npz --name down_main_s{s} --ns 2 5 10 25 --seeds 1 --seed0 {s} --ft_steps 150 --deadline {max(5, left(D) - 12):.0f} {wb}"
dn = f"{PY} downstream.py --ckpt ckpt/pre_nodiv.npz --name down_nodiv_s0 --ns 2 5 10 25 --seeds 3 --no_ft --deadline {max(5, left(D) - 12):.0f} {wb}"
run_par([dm(0), dm(1), dm(2), dn], int(max(5, left(D) - 8) * 60 + 120))
for c in [f"{PY} plot.py pre_main 'down_main_s*' main", f"{PY} plot.py pre_nodiv 'down_nodiv_s*' nodiv"]:
    subprocess.run(c, shell=True, env=env, timeout=300)
print("full done %.1f min" % ((time.time() - T0) / 60))
