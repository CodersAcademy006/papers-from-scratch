"""A3C (asynchronous, Hogwild-style workers on shared-memory parameters + shared RMSProp) and synchronous A2C on a real gymnasium env.
--algo a3c: --workers processes, each with its own env, pull theta, run an n-step segment, apply its gradient to the SHARED theta and the SHARED
RMSProp statistics g with no lock. --algo a2c: --workers envs in lockstep in ONE process, one batched update. Offline wandb by default.
Wall clock starts after every worker has built its env (process start-up is not counted). --deadline is whole-run minutes, checked inside every
worker loop. --stop-at THR stops when the mean of the last 50 training episodes >= THR (time-to-threshold runs)."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(k, "1")
os.environ.setdefault("WANDB_MODE", "offline")
import argparse, json, time
import multiprocessing as mp
import numpy as np
from a3c import Net, Roll, grad_step, rmsprop, init_theta, nparams, greedy_eval, first_hit

K = 8  # per-worker EMA stats: ent, vloss, pg, adv_std, adv_mean, v_mean, ev, gnorm
MAXEP = 200000


def worker(wid, a, theta_sh, gsq_sh, cnt, eps_buf, stop, wsteps, stats, barrier, t_abs_deadline):
    theta = np.frombuffer(theta_sh, np.float64); gsq = np.frombuffer(gsq_sh, np.float64); eb = np.frombuffer(eps_buf, np.float64).reshape(-1, 4)
    st = np.frombuffer(stats, np.float64).reshape(-1, K); ws = np.frombuffer(wsteps, np.int64)
    roll = Roll(a.env, 1, a.seed * 100 + wid); rng = np.random.default_rng(a.seed * 100 + wid + 7)
    loc = np.zeros_like(theta); net = Net(roll.nobs, roll.nact, loc, np.zeros_like(theta)); ema = np.zeros(K); first = True
    barrier.wait()
    while not stop.value:
        if time.time() > t_abs_deadline or cnt[0] >= a.max_steps: break  # deadline checked inside the inner loop, every segment
        loc[:] = theta  # theta' = theta
        d, done = grad_step(net, roll, a.nstep, a.gamma, a.beta, a.cv, rng, a.adv_norm, a.trunc_terminal)
        delta = net.g.copy(); gn = float(np.linalg.norm(delta))
        if a.max_gn and gn > a.max_gn: delta *= a.max_gn / gn
        lr = a.lr * max(0.0, 1 - cnt[0] / a.max_steps) if a.lr_anneal else a.lr
        drift = float(np.linalg.norm(theta - loc) / (np.linalg.norm(loc) + 1e-12))  # how stale the gradient is at apply time
        rel = rmsprop(theta, gsq, delta, lr, a.alpha, a.eps)  # lock-free write to shared theta and shared g
        with cnt.get_lock():
            cnt[0] += d["steps"]; ws[wid] += d["steps"]
            for r, l in done:
                i = int(cnt[1])
                if i < MAXEP: eb[i] = (cnt[0], time.time(), r, l)
                cnt[1] = i + 1
        v = np.array([d["ent"], d["vloss"], d["pg"], d["adv_std"], d["adv_mean"], d["v_mean"], d["ev"], gn])
        ema = v if first else 0.95 * ema + 0.05 * v; first = False; st[wid] = ema; cnt[2] = drift; cnt[3] = lr; cnt[4] = rel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1"); p.add_argument("--algo", default="a3c", choices=["a3c", "a2c"])
    p.add_argument("--workers", type=int, default=4); p.add_argument("--nstep", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=200000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--no-lr-anneal", dest="lr_anneal", action="store_false")
    p.add_argument("--alpha", type=float, default=0.99); p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--gamma", type=float, default=0.99); p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--cv", type=float, default=0.5); p.add_argument("--max-gn", type=float, default=0.0)
    p.add_argument("--pi-gain", type=float, default=0.01); p.add_argument("--adv-norm", action="store_true"); p.add_argument("--trunc-terminal", action="store_true")
    p.add_argument("--stop-at", type=float, default=None); p.add_argument("--final-eps", type=int, default=20)
    p.add_argument("--deadline", type=float, default=20); p.add_argument("--tag", default=None)
    p.add_argument("--wandb", action="store_true"); p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke: a.max_steps, a.final_eps, a.deadline = 4000, 2, 3
    tag = a.tag or f"{a.env.split('-')[0].lower()}-{a.algo}-w{a.workers}-n{a.nstep}-b{a.beta}-s{a.seed}"
    os.makedirs("logs", exist_ok=True)
    import gymnasium as gym
    e0 = gym.make(a.env); nobs, nact = int(e0.observation_space.shape[0]), int(e0.action_space.n); P = nparams(nobs, nact)
    ctx = mp.get_context("spawn"); W = a.workers if a.algo == "a3c" else 1
    theta_sh, gsq_sh = ctx.RawArray("d", P), ctx.RawArray("d", P); theta = np.frombuffer(theta_sh, np.float64); gsq = np.frombuffer(gsq_sh, np.float64)
    theta[:] = init_theta(nobs, nact, 64, a.seed, a.pi_gain)
    cnt = ctx.Array("d", [0.0] * 5)  # steps, episodes, drift, lr, relstep (floats are exact for counts < 2^53)
    eps_buf = ctx.RawArray("d", MAXEP * 4); eb = np.frombuffer(eps_buf, np.float64).reshape(-1, 4)
    stop = ctx.Value("i", 0); wsteps = ctx.RawArray("q", W); stats = ctx.RawArray("d", W * K); st = np.frombuffer(stats, np.float64).reshape(W, K)
    ws = np.frombuffer(wsteps, np.int64)
    run = None
    if a.wandb:
        import wandb
        for mode in (os.environ.get("WANDB_MODE", "offline"), "offline", "disabled"):
            try:
                os.environ["WANDB_MODE"] = mode
                run = wandb.init(project="papers-from-scratch", entity=os.environ.get("WANDB_ENTITY") or None, group="35_a3c", name=tag, config=vars(a),
                                 settings=wandb.Settings(init_timeout=60)); break
            except Exception as ex: print("wandb init failed in mode", mode, ":", repr(ex)[:150], flush=True)
    hist, stop_reason, t0, last_log = [], "steps", None, 0.0

    def row(step, wall, eps_arr, w_steps, st_mean, drift, lr, rel):
        r = dict(global_step=step, wall_s=wall, episodes=len(eps_arr), steps_per_s=step / max(wall, 1e-9), lr=lr, theta_norm=float(np.linalg.norm(theta)),
                 rms_g_mean=float(gsq.mean()), staleness=drift, rel_step=rel, worker_steps_min=int(min(w_steps)), worker_steps_max=int(max(w_steps)),
                 worker_imbalance=float(max(w_steps) / max(min(w_steps), 1)), steps_per_s_per_worker=step / max(wall, 1e-9) / W)
        if len(eps_arr):
            last = eps_arr[-50:, 2]; r.update(ep_ret_mean50=float(last.mean()), ep_ret_max50=float(last.max()), ep_ret_min50=float(last.min()),
                                              ep_ret_last=float(eps_arr[-1, 2]), ep_len_mean50=float(eps_arr[-50:, 3].mean()))
        r.update(dict(zip(("entropy", "value_loss", "pg_loss", "adv_std", "adv_mean", "value_mean", "explained_var", "grad_norm"), map(float, st_mean))))
        return r

    if a.algo == "a3c":
        barrier = ctx.Barrier(W + 1); t_dl = time.time() + a.deadline * 60 + 120
        procs = [ctx.Process(target=worker, args=(i, a, theta_sh, gsq_sh, cnt, eps_buf, stop, wsteps, stats, barrier, t_dl), daemon=True) for i in range(W)]
        # workers get a late absolute deadline (start-up slack); the parent enforces the exact one through `stop`
        for q in procs: q.start()
        barrier.wait(); t0 = time.time(); t_end = t0 + a.deadline * 60
        while True:
            time.sleep(0.2)  # fine poll so the stop condition overshoots by <0.2 s; logged once a second
            n = int(cnt[1]); eps_arr = eb[:min(n, MAXEP)].copy(); wall = time.time() - t0
            if time.time() - last_log > 1.0:
                last_log = time.time(); r = row(int(cnt[0]), wall, eps_arr, ws.copy(), st.mean(0), cnt[2], cnt[3], cnt[4]); hist.append(r)
                if run: run.log(r, step=int(cnt[0]))
                print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if not k.startswith("worker_steps")}), flush=True)
            if cnt[0] >= a.max_steps: stop_reason = "steps"; break
            if a.stop_at is not None and len(eps_arr) >= 50 and eps_arr[-50:, 2].mean() >= a.stop_at: stop_reason = "threshold"; break
            if time.time() > t_end: stop_reason = "deadline"; break
            if not any(q.is_alive() for q in procs): stop_reason = "workers_exited"; break
        stop.value = 1
        for q in procs: q.join(20)
        for q in procs:
            if q.is_alive(): q.terminate()
        wall = time.time() - t0; n = int(cnt[1]); eps_arr = eb[:min(n, MAXEP)].copy(); eps_arr[:, 1] -= t0  # episode stamps -> seconds since start
        r = row(int(cnt[0]), wall, eps_arr, ws.copy(), st.mean(0), cnt[2], cnt[3], cnt[4]); hist.append(r)  # final row, so even a 0.5 s smoke run logs
        if run: run.log(r, step=int(cnt[0]))
    else:  # synchronous A2C: n envs in lockstep, one batched update per segment, same RMSProp
        roll = Roll(a.env, a.workers, a.seed * 100); rng = np.random.default_rng(a.seed * 100 + 7); net = Net(nobs, nact, theta, np.zeros_like(theta))
        t0 = time.time(); t_end = t0 + a.deadline * 60; steps, eps_list, last_log, ema = 0, [], 0.0, None
        while steps < a.max_steps and time.time() < t_end:
            d, done = grad_step(net, roll, a.nstep, a.gamma, a.beta, a.cv, rng, a.adv_norm, a.trunc_terminal); delta = net.g.copy(); gn = float(np.linalg.norm(delta))
            if a.max_gn and gn > a.max_gn: delta *= a.max_gn / gn
            lr = a.lr * max(0.0, 1 - steps / a.max_steps) if a.lr_anneal else a.lr
            rel = rmsprop(theta, gsq, delta, lr, a.alpha, a.eps); steps += d["steps"]
            for r_, l_ in done: eps_list.append((steps, time.time() - t0, r_, l_))
            v = np.array([d["ent"], d["vloss"], d["pg"], d["adv_std"], d["adv_mean"], d["v_mean"], d["ev"], gn]); ema = v if ema is None else 0.95 * ema + 0.05 * v
            if time.time() - last_log > 1.0:
                last_log = time.time(); eps_arr = np.array(eps_list).reshape(-1, 4)
                r = row(steps, time.time() - t0, eps_arr, [steps], ema, 0.0, lr, rel); hist.append(r)
                if run: run.log(r, step=steps)
                print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if not k.startswith("worker_steps")}), flush=True)
            if a.stop_at is not None and len(eps_list) >= 50 and np.mean([e[2] for e in eps_list[-50:]]) >= a.stop_at: stop_reason = "threshold"; break
        else: stop_reason = "steps" if steps >= a.max_steps else "deadline"
        wall = time.time() - t0; eps_arr = np.array(eps_list).reshape(-1, 4); cnt[0], cnt[1] = steps, len(eps_list)
        r = row(steps, wall, eps_arr, [steps], ema, 0.0, lr, rel); hist.append(r)
        if run: run.log(r, step=steps)
    fe = greedy_eval(a.env, theta, nobs, nact, a.final_eps, a.seed + 777)
    summary = dict(steps=int(cnt[0]), wall_s=wall, stop=stop_reason, final_eval_mean=float(np.mean(fe)), final_eval_std=float(np.std(fe)), final_eval_min=float(np.min(fe)),
                   hit_195=first_hit(eps_arr, 195.0) if "CartPole" in a.env else None, hit_m100=first_hit(eps_arr, -100.0) if "Acrobot" in a.env else None)
    json.dump(dict(args=vars(a), hist=hist, episodes=np.round(eps_arr, 3).tolist(), final_eval=fe, summary=summary), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
    if not a.smoke: np.save(f"logs/{tag}-theta.npy", theta)
    print("final eval %d eps: mean %.1f std %.1f min %.1f" % (len(fe), np.mean(fe), np.std(fe), np.min(fe)), flush=True)
    if run:
        for k_, v_ in summary.items():
            if not isinstance(v_, dict) and v_ is not None: run.summary[k_] = v_
        run.log({"final_return_hist": __import__("wandb").Histogram(eps_arr[:, 2])}) if len(eps_arr) else None
        run.finish()
    print("done", tag, stop_reason, "%.1f s" % wall, flush=True)


if __name__ == "__main__": main()
