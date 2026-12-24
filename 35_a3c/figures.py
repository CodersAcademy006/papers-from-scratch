"""Figures + results table from logs/*.json. usage: python figures.py [PREFIX]  (PREFIX = log-name prefix, default '' = all runs; figures get the prefix).
Tags: {env}-{algo}-w{workers}-n{nstep}-b{beta}-s{seed}. Threshold: CartPole mean of last 50 training episodes >= 195, Acrobot >= -100."""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from a3c import first_hit

PRE = sys.argv[1] if len(sys.argv) > 1 else ""
THR = {"cartpole": 195.0, "acrobot": -100.0}
os.makedirs("figures", exist_ok=True)
runs = []
for f in sorted(glob.glob(f"logs/{PRE}*.json")):
    if "gradcheck" in f or "smoke" in f or "tune" in f or "driver" in f: continue
    d = json.load(open(f)); a = d["args"]; env = a["env"].split("-")[0].lower()
    if "episodes" not in d: continue
    runs.append(dict(env=env, algo=a["algo"], w=a["workers"], n=a["nstep"], b=a["beta"], seed=a["seed"], eps=np.array(d["episodes"]).reshape(-1, 4), s=d["summary"], hist=d["hist"], stop=a.get("stop_at")))
if not runs: raise SystemExit("no runs")


def sel(env, **kw): return [r for r in runs if r["env"] == env and all(r[k] == v for k, v in kw.items())]


def hit(r, thr=None):
    return first_hit(r["eps"], THR[r["env"]] if thr is None else thr)


def curve(r, grid, xi=0):
    e = r["eps"]
    if len(e) < 50: return np.full(len(grid), np.nan)
    m = np.convolve(e[:, 2], np.ones(50) / 50, "valid"); x = e[49:, xi]; return np.interp(grid, x, m, left=np.nan, right=np.nan)


def band(ax, rs, xi, xmax, label, **kw):
    if not rs: return
    g = np.linspace(0, xmax, 200); C = np.array([curve(r, g, xi) for r in rs]); mu = np.nanmean(C, 0); sd = np.nanstd(C, 0)
    ax.plot(g, mu, label=f"{label} (n={len(rs)})", **kw); ax.fill_between(g, mu - sd, mu + sd, alpha=0.15, color=ax.lines[-1].get_color())


rows = []  # table rows
for env in ("cartpole", "acrobot"):
    if not sel(env): continue
    # speedup: time/steps to threshold by workers, a3c vs a2c
    sp = {}
    for algo in ("a3c", "a2c"):
        for w in (1, 2, 4):
            rs = [r for r in sel(env, algo=algo, w=w, n=5, b=0.01) if r["stop"] is not None]
            if not rs: continue
            h = [hit(r) for r in rs]; ok = [x for x in h if x]
            sp[(algo, w)] = dict(n=len(rs), reached=len(ok), wall=[x["wall_s"] for x in ok], steps=[x["step"] for x in ok],
                                 sps=[r["s"]["steps"] / r["s"]["wall_s"] for r in rs])
    if sp:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        for algo, c in (("a3c", "#2a7f62"), ("a2c", "#c0392b")):
            ws = [w for w in (1, 2, 4) if (algo, w) in sp and sp[(algo, w)]["wall"]]
            if not ws: continue
            m = [np.mean(sp[(algo, w)]["wall"]) for w in ws]; s = [np.std(sp[(algo, w)]["wall"]) for w in ws]
            ax[0].errorbar(ws, m, s, marker="o", color=c, label=algo.upper(), capsize=3)
            ax[1].errorbar(ws, [np.mean(sp[(algo, w)]["steps"]) for w in ws], [np.std(sp[(algo, w)]["steps"]) for w in ws], marker="o", color=c, label=algo.upper(), capsize=3)
            ax[2].plot(ws, [np.mean(sp[(algo, w)]["sps"]) for w in ws], marker="o", color=c, label=algo.upper())
        ax[2].plot([1, 2, 4], [np.mean(sp[("a3c", 1)]["sps"]) * k for k in (1, 2, 4)] if ("a3c", 1) in sp else [], "k--", lw=0.8, label="ideal linear (A3C)")
        for a_, t, y in zip(ax, ("wall-clock to threshold (s)", "env steps to threshold", "throughput (env steps / s)"), ("s", "steps", "steps/s")):
            a_.set_xscale("log", base=2); a_.set_xticks([1, 2, 4]); a_.set_xticklabels(["1", "2", "4"]); a_.set_xlabel("workers (A3C procs / A2C envs)"); a_.set_title(f"{env}: {t}"); a_.legend(fontsize=8)
        ax[0].set_yscale("log"); plt.tight_layout(); plt.savefig(f"figures/{PRE}{env}_speedup.png", dpi=130); plt.close()
        for (algo, w), v in sorted(sp.items()):
            rows.append((env, "speedup", f"{algo} w={w}", f"{v['reached']}/{v['n']}", "%.1f +- %.1f" % (np.mean(v["wall"]) if v["wall"] else np.nan, np.std(v["wall"]) if v["wall"] else np.nan),
                         "%.0f +- %.0f" % (np.mean(v["steps"]) if v["steps"] else np.nan, np.std(v["steps"]) if v["steps"] else np.nan), "%.0f" % np.mean(v["sps"])))
    # curves: speedup runs by wall clock and by steps
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4)); cols = {1: "#1f77b4", 2: "#ff7f0e", 4: "#2ca02c"}
    for algo, ls in (("a3c", "-"), ("a2c", ":")):
        for w in (1, 2, 4):
            rs = [r for r in sel(env, algo=algo, w=w, n=5, b=0.01) if r["stop"] is not None]
            if not rs: continue
            xs = max(r["eps"][-1, 1] for r in rs); band(ax[0], rs, 1, xs, f"{algo} w={w}", color=cols[w], ls=ls)
            xs = max(r["eps"][-1, 0] for r in rs); band(ax[1], rs, 0, xs, f"{algo} w={w}", color=cols[w], ls=ls)
    for a_, x in zip(ax, ("wall-clock seconds", "env steps")):
        a_.axhline(THR[env], color="#555", ls="--", lw=0.8); a_.set_xlabel(x); a_.set_ylabel("mean return, last 50 training episodes"); a_.set_title(f"{env}: learning curves"); a_.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"figures/{PRE}{env}_curves.png", dpi=130); plt.close()
    # ablations (fixed budget runs: no stop_at)
    for name, key, vals in (("nstep", "n", (1, 5, 20)), ("entropy", "b", (0.0, 0.01, 0.05))):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); any_ = False
        for v, c in zip(vals, ("#1f77b4", "#ff7f0e", "#2ca02c")):
            kw = {key: v, "algo": "a3c"}
            if key == "n": kw["b"] = 0.01
            else: kw["n"] = 5
            rs = [r for r in sel(env, **kw) if r["stop"] is None]
            if not rs: continue
            any_ = True; xs = min(r["eps"][-1, 0] for r in rs); band(ax[0], rs, 0, xs, f"{key}={v}", color=c)
            ent = [[h["entropy"] for h in r["hist"]] for r in rs]; L = min(map(len, ent)); ax[1].plot(np.mean([e[:L] for e in ent], 0), color=c, label=f"{key}={v}")
            gn = [[h["grad_norm"] for h in r["hist"]] for r in rs]; ax[2].plot(np.mean([e[:L] for e in gn], 0), color=c, label=f"{key}={v}")
            aucs = [np.nanmean(curve(r, np.linspace(0, xs, 100))) for r in rs]; fin = [np.mean(r["eps"][-50:, 2]) for r in rs]; hh = [hit(r) for r in rs]
            rows.append((env, f"ablation {name}", f"{key}={v}", f"{sum(bool(x) for x in hh)}/{len(rs)}", "AUC %.1f +- %.1f" % (np.mean(aucs), np.std(aucs)),
                         "steps-to-thr %.0f" % np.mean([x["step"] for x in hh if x]) if any(hh) else "steps-to-thr n/a", "final50 %.1f +- %.1f" % (np.mean(fin), np.std(fin))))
        if not any_: plt.close(); continue
        ax[0].axhline(THR[env], color="#555", ls="--", lw=0.8); ax[0].set_xlabel("env steps"); ax[0].set_ylabel("mean return, last 50 training episodes"); ax[0].set_title(f"{env}: {name} ablation"); ax[0].legend(fontsize=8)
        ax[1].set_xlabel("log row (about 1 s)"); ax[1].set_ylabel("policy entropy (nats)"); ax[1].set_title("entropy"); ax[1].legend(fontsize=8)
        ax[2].set_xlabel("log row (about 1 s)"); ax[2].set_ylabel("gradient norm (EMA)"); ax[2].set_title("grad norm"); ax[2].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(f"figures/{PRE}{env}_ablation_{name}.png", dpi=130); plt.close()
    # Hogwild diagnostics from the a3c runs: staleness and worker imbalance vs workers
    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); any_ = False
    for w, c in ((1, "#1f77b4"), (2, "#ff7f0e"), (4, "#2ca02c")):
        rs = sel(env, algo="a3c", w=w, n=5, b=0.01)
        if not rs: continue
        any_ = True; st = [np.mean([h["staleness"] for h in r["hist"]]) for r in rs]; im = [np.mean([h["worker_imbalance"] for h in r["hist"]]) for r in rs]
        ax[0].bar(str(w), np.mean(st), yerr=np.std(st), color=c); ax[1].bar(str(w), np.mean(im), yerr=np.std(im), color=c)
    if any_:
        ax[0].set_title(f"{env}: mean gradient staleness |theta_now - theta'| / |theta'|"); ax[0].set_xlabel("workers"); ax[1].set_title("worker step imbalance max/min"); ax[1].set_xlabel("workers")
        plt.tight_layout(); plt.savefig(f"figures/{PRE}{env}_hogwild.png", dpi=130)
    plt.close()
with open(f"logs/{PRE}results_table.md", "w") as f:
    f.write("| env | experiment | arm | runs reaching thr | wall-clock to thr (s) / AUC | env steps to thr | throughput / final50 |\n|---|---|---|---|---|---|---|\n")
    for r in rows: f.write("| " + " | ".join(r) + " |\n")
print(open(f"logs/{PRE}results_table.md").read())
