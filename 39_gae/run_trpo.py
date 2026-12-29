"""lambda x gamma sweep with TRPO. One json per run in logs/trpo/ (existing files are skipped, so it resumes).
  python run_trpo.py --smoke | python run_trpo.py --procs 4 --deadline-min 150"""
import argparse, itertools, json, os, time
from multiprocessing import Pool
import numpy as np
from trpo import train

GAMMAS = [0.96, 0.98, 0.99, 1.0]
LAMS = [0.0, 0.5, 0.9, 0.92, 0.96, 0.98, 0.99, 1.0]


def job(a):
    g, l, s, iters, n_traj, max_len, out, deadline = a
    path = f"{out}/g{g}_l{l}_s{s}.json"
    if os.path.exists(path):
        return "cached"
    if time.time() > deadline:
        return "skipped"
    t = time.time()
    H, _, _ = train(g, l, s, iters, n_traj, max_len)
    H["config"] = dict(gamma=g, lam=l, seed=s, iters=iters, n_traj=n_traj, max_len=max_len, delta=0.01, v_eps=0.01)
    H["wall_sec"] = time.time() - t
    json.dump(H, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return "done"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--deadline-min", type=float, default=150); ap.add_argument("--out", default="logs/trpo")
    a = ap.parse_args()
    n_traj, max_len = 20, 1000
    gammas, lams = GAMMAS, LAMS
    if a.smoke:
        a.seeds, a.iters, gammas, lams, a.out, n_traj, max_len = 1, 3, [0.99, 1.0], [0.0, 0.96, 1.0], a.out + "_smoke", 4, 100
    os.makedirs(a.out, exist_ok=True)
    deadline = time.time() + 60 * a.deadline_min
    jobs = [(g, l, s, a.iters, n_traj, max_len, a.out, deadline)
            for s, g, l in itertools.product(range(a.seeds), gammas, lams)]   # seed-major: a cut leaves whole grids
    t0 = time.time(); count = {}
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(job, jobs)):
            count[r] = count.get(r, 0) + 1
            if (i + 1) % 32 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)} {count} {time.time() - t0:.0f}s", flush=True)
