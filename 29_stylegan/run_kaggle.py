"""Driver for the Kaggle notebook and local grids. --smoke: one real-data pass through every code path. --full MIN [--seeds N --steps S]: variants x seeds, 3 jobs in
parallel, a job starts only if time is left, each job gets the remaining time as its in-loop deadline. --aggregate: tables + comparison figure from logs/final_*.json."""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.time()
VARS = ("nomap", "map", "map_mix")


def agg(prefix=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = {v: [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/logs/final_{prefix}{v}_s*.json")) if "smoke" not in f] for v in VARS}
    R = {v: r for v, r in R.items() if r}; ms = lambda v, k: (np.mean([r[k] for r in R[v]]), np.std([r[k] for r in R[v]]))
    lines = ["| variant | seeds | steps | FD (lower better) | FD psi=0.7 | PPL | class entropy (max 2.303) | mix coarse: digit==B | mix middle: ==B | mix fine: ==B |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v, rs in R.items():
        mx = lambda g: np.mean([r["mixing"][g]["same_as_B"] for r in rs]); fmt = lambda k: "%.1f +- %.1f" % ms(v, k)
        lines.append(f"| {v} | {len(rs)} | {rs[0]['steps']} | {fmt('fd')} | {fmt('fd_psi0.7')} | {fmt('ppl')} | {'%.3f +- %.3f' % ms(v, 'class_entropy')} | {mx('coarse'):.2f} | {mx('middle'):.2f} | {mx('fine'):.2f} |")
    lines.append(f"\nFD floor (real train vs real test, 2000 each): {next(iter(R.values()))[0]['fd_floor']:.2f}")
    open(f"{HERE}/logs/results_table.md", "w").write("\n".join(lines)); print("\n".join(lines))
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6)); cols = {"nomap": "#78909C", "map": "#1565C0", "map_mix": "#2E7D32"}
    for a, k, t in zip(ax[:3], ("fd", "ppl", "class_entropy"), ("FD (lower better)", "PPL (feature-space, lower = smoother)", "class entropy (higher = more coverage)")):
        for i, v in enumerate(R): a.bar(i, ms(v, k)[0], yerr=ms(v, k)[1], color=cols[v], capsize=3); [a.plot(i, r[k], "k.", ms=4) for r in R[v]]
        a.set_xticks(range(len(R))); a.set_xticklabels(list(R), fontsize=8); a.set_title(t, fontsize=9)
    w = .25
    for j, g in enumerate(("coarse", "middle", "fine")):
        for i, v in enumerate(R): ax[3].bar(j + (i - 1) * w, np.mean([r["mixing"][g]["same_as_B"] for r in R[v]]), w, color=cols[v], label=v if j == 0 else None)
    ax[3].set_xticks(range(3)); ax[3].set_xticklabels(["coarse", "middle", "fine"]); ax[3].set_title("mixing: P(digit class == source B)", fontsize=9); ax[3].legend(fontsize=7)
    fig.suptitle("29_stylegan ablation, dots = seeds", fontsize=9); fig.tight_layout(); fig.savefig(f"{HERE}/figures/ablation_{prefix or 'all'}.png", dpi=130)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--smoke", action="store_true"); p.add_argument("--full", type=float); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=4000); p.add_argument("--par", type=int, default=3); p.add_argument("--aggregate", action="store_true"); p.add_argument("--prefix", default="")
    a = p.parse_args(); env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_CONSOLE="off")
    if a.aggregate: return agg(a.prefix)
    if a.smoke:
        for v in VARS: assert subprocess.run([sys.executable, "train.py", "--variant", v, "--smoke", "--tag", f"{v}_s0"], env=env, timeout=900, cwd=HERE).returncode == 0
        return
    jobs = [(v, s) for s in range(a.seeds) for v in VARS]; run, done = [], []; budget = a.full * 60
    while jobs or run:
        for r in list(run):
            if r[0].poll() is not None: run.remove(r); done.append((r[1], r[0].returncode)); print("JOB DONE", r[1], r[0].returncode, f"{time.time() - T0:.0f}s", flush=True)
        left = budget - (time.time() - T0)
        while jobs and len(run) < a.par and left > 180:
            v, s = jobs.pop(0); tag = f"{a.prefix}{v}_s{s}"; ev = max(200, a.steps // 8)
            run.append((subprocess.Popen([sys.executable, "train.py", "--variant", v, "--seed", str(s), "--steps", str(a.steps), "--eval-every", str(ev), "--tag", tag, "--deadline-sec", str(left - 150)], env=env, cwd=HERE), tag)); print("JOB START", tag, flush=True)
        if left <= 180 and jobs: print("DEADLINE: dropping", jobs, flush=True); jobs = []
        time.sleep(2)
    json.dump(done, open(f"{HERE}/logs/driver_summary.json", "w")); agg(a.prefix)


if __name__ == "__main__": main()
