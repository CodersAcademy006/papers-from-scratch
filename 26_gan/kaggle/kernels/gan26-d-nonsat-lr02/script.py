import os, shutil, subprocess, sys, glob
os.makedirs("/kaggle/working/src", exist_ok=True)
for f in glob.glob("/kaggle/input/**/*.py", recursive=True):
    shutil.copy(f, "/kaggle/working/src")
os.chdir("/kaggle/working/src")
def run(cmd, timeout):
    print("RUN", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, timeout=timeout)
    print("rc", r.returncode, flush=True)
    return r.returncode
# stage 1: smoke on real MNIST through every code path (train, eval, final, wandb offline)
rc = run(sys.executable + " train.py --tag smoke --epochs 2 --max_iters 20 --eval_n 500 --final_n 1000 --wandb_offline --group 26_gan_smoke_kaggle --deadline_min 5", 600)
assert rc == 0, "smoke failed"
# stage 2: full run, own wall-clock deadline
run(sys.executable + " train.py --tag gan26-d-nonsat-lr02 --epochs 60 --loss nonsat --lr_d 0.02 --lr_g 0.02 --k 1 --lr_decay 0.97 --wandb_offline --deadline_min 200 --final_n 10000 --eval_n 2000", 13000)
for d in ("logs", "figures", "wandb", "checkpoints"):
    if os.path.exists(d):
        shutil.copytree(d, "/kaggle/working/out_" + d, dirs_exist_ok=True)
shutil.rmtree("/kaggle/working/src")
