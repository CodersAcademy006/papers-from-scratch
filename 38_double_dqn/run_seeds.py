"""Kaggle driver for issue #115: synthetic Fig 1/2, then DQN vs Double DQN on 30 new seeds (100-129), then the pre-registered
CartPole test. --smoke: all code paths, 2 seeds, tiny runs. --full MIN: whole-run budget in minutes, 4 single-thread jobs."""
import subprocess, sys, time, os, json
import numpy as np
from scipy import stats

T0 = time.time()
smoke = sys.argv[1] == "--smoke"; total = 12 if smoke else int(sys.argv[2])
sfx = "-smoke" if smoke else ""
envs, algos = ["CartPole-v1", "Acrobot-v1"], ["dqn", "ddqn"]
seeds = [100, 101] if smoke else list(range(100, 130))
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
os.makedirs("logs", exist_ok=True); os.makedirs("figures", exist_ok=True)
subprocess.run([sys.executable, "synthetic.py"] + (["--smoke"] if smoke else []), check=True, timeout=300)

jobs = [(e, al, s) for e in envs for s in seeds for al in algos]  # CartPole (primary) first, arms balanced
procs, summ = [], []
while jobs or procs:
    over = time.time() - T0 > (total - 3) * 60
    for p in list(procs):
        if p[0].poll() is None and (over or time.time() - p[2] > 14 * 60): p[0].kill(); p[0].wait()
        if p[0].poll() is not None:
            summ.append(dict(tag=p[1], rc=p[0].returncode, min=round((time.time() - p[2]) / 60, 2))); procs.remove(p)
            json.dump(summ, open(f"logs/driver_summary{sfx}.json", "w"), indent=1)
            print(len(summ), summ[-1], "elapsed %.1f min" % ((time.time() - T0) / 60), flush=True)
    if time.time() - T0 > (total - 10) * 60: jobs = []  # no new job in the last 10 min
    while jobs and len(procs) < 4:
        e, al, s = jobs.pop(0); tag = f"{e.split('-')[0].lower()}-{al}-s{s}"
        c = [sys.executable, "train.py", "--env", e, "--algo", al, "--seed", str(s), "--tag", tag, "--steps", "100000",
             "--deadline", "9", "--probe-states", "100", "--probe-eps", "10"] + (["--smoke"] if smoke else [])
        procs.append((subprocess.Popen(c, stdout=open(f"logs/{tag}{sfx}.log", "w"), stderr=subprocess.STDOUT, env=env), tag, time.time()))
    time.sleep(2)


def per_seed(e, al, what):
    out = []
    for s in seeds:
        f = f"logs/{e}-{al}-s{s}{sfx}.json"
        if not os.path.exists(f): continue
        d = json.load(open(f))
        steps = d["args"]["steps"]
        if "final_eval" not in d or d["hist"][-1]["step"] != steps: continue  # only complete runs count
        if what == "bias": out.append(np.mean([h["probe_bias"] for h in d["hist"] if h["step"] > steps / 2]))
        else: out.append(np.mean(d["final_eval"]))
    return np.array(out, float)


def compare(e, what):
    a, b = per_seed(e, "dqn", what), per_seed(e, "ddqn", what)
    r = dict(env=e, metric=what, n_dqn=len(a), n_ddqn=len(b))
    if len(a) < 2 or len(b) < 2: return r
    rng = np.random.default_rng(0)
    boot = rng.choice(a, (10000, len(a))).mean(1) - rng.choice(b, (10000, len(b))).mean(1)
    r.update(dqn_mean=a.mean(), dqn_sd=a.std(ddof=1), ddqn_mean=b.mean(), ddqn_sd=b.std(ddof=1), diff_dqn_minus_ddqn=a.mean() - b.mean(),
             welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue, ci95=list(np.percentile(boot, [2.5, 97.5])))
    return {k: (float(v) if isinstance(v, np.floating) else [float(x) for x in v] if isinstance(v, list) else v) for k, v in r.items()}


primary = compare("cartpole", "bias")
primary["pass"] = bool(min(primary["n_dqn"], primary["n_ddqn"]) >= 20 and primary["diff_dqn_minus_ddqn"] > 0
                       and primary["welch_p"] < 0.05 and primary["ci95"][0] > 0)
res = dict(primary=primary, exploratory=[compare("acrobot", "bias"), compare("cartpole", "return"), compare("acrobot", "return")],
           jobs_done=len(summ), jobs_failed=[s for s in summ if s["rc"] != 0])
json.dump(res, open(f"logs/test_results{sfx}.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)
if smoke:
    sys.exit(1 if res["jobs_failed"] or primary["n_dqn"] != 2 or primary["n_ddqn"] != 2 else 0)
subprocess.run([sys.executable, "figures.py"], timeout=600)
