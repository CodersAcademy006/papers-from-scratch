"""Kaggle driver: copy, repeat copy, associative recall in priority order, each with its own share of the deadline
(runs check the deadline inside the training loop and still do the final generalisation eval). One seed per config (budget).
usage: python run_full.py TOTAL_MINUTES [--tiny]"""
import subprocess, sys, time
total = float(sys.argv[1]); tiny = "--tiny" in sys.argv
t0 = time.time()
# (task, models, iters, tmax, share of the time, lr)
PLAN = [("copy", "ntm_lstm ntm_ff lstm lstm256", 8000, 20, 0.50), ("repeat", "ntm_lstm ntm_ff lstm lstm256", 6000, 5, 0.25), ("assoc", "ntm_lstm ntm_ff lstm lstm256", 6000, 6, 0.25)]
for i, (task, models, iters, tmax, share) in enumerate(PLAN):
    left = total - (time.time() - t0) / 60 - 3          # keep 3 min for figures
    dl = left * share / sum(p[4] for p in PLAN[i:])      # this stage's slice of what is left
    if tiny: iters, dl = 6, 3
    if dl < 2: print("skipping", task, "no time left"); continue
    cmd = f"{sys.executable} run_experiment.py --tasks {task} --models {models} --iters {iters} --tmax {tmax if not tiny else 2} --lr 2e-3 --procs 4 --tag kaggle --deadline-min {dl:.1f} --no-figures"
    if tiny: cmd += " --H 16 --N 16 --M 8 --batch 4"
    print("RUN", cmd, flush=True); subprocess.run(cmd, shell=True, timeout=int(dl * 60 + 600))
subprocess.run(f"{sys.executable} figures.py kaggle", shell=True, timeout=600)
print("run_full done in %.1f min" % ((time.time() - t0) / 60))
