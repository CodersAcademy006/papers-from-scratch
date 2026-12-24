"""Train PPO (Algorithm 1) on a real gymnasium env. Offline wandb by default. --deadline is whole-run minutes."""
import argparse, json, os, time
import numpy as np
os.environ.setdefault("WANDB_MODE", "offline")
from nn import ActorCritic, Adam, ppo_loss
from ppo import Envs, RunNorm, gae

p = argparse.ArgumentParser()
p.add_argument("--env", default="CartPole-v1"); p.add_argument("--steps", type=int, default=150000)
p.add_argument("--seed", type=int, default=0); p.add_argument("--mode", default="clip", choices=["clip", "noclip", "kl"])
p.add_argument("--eps", type=float, default=0.2); p.add_argument("--beta", type=float, default=1.0)
p.add_argument("--dtarg", type=float, default=0.01); p.add_argument("--kl-fixed", action="store_true")
p.add_argument("--nenv", type=int, default=8); p.add_argument("--T", type=int, default=256)
p.add_argument("--epochs", type=int, default=10); p.add_argument("--mb", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lam", type=float, default=0.95); p.add_argument("--c1", type=float, default=0.5)
p.add_argument("--c2", type=float, default=0.0); p.add_argument("--max-gn", type=float, default=0.5)
p.add_argument("--rew-scale", type=float, default=1.0); p.add_argument("--obs-norm", action="store_true")
p.add_argument("--no-adv-norm", action="store_true"); p.add_argument("--log-std0", type=float, default=0.0)
p.add_argument("--eval-every", type=int, default=5); p.add_argument("--eval-eps", type=int, default=5)
p.add_argument("--final-eps", type=int, default=50)
p.add_argument("--deadline", type=float, default=20); p.add_argument("--tag", default=None)
p.add_argument("--wandb", action="store_true"); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.smoke: a.steps, a.eval_eps, a.final_eps, a.eval_every = 3 * a.nenv * a.T, 1, 2, 1
t0 = time.time(); dl = a.deadline * 60
tag = a.tag or f"{a.env.split('-')[0].lower()}-{a.mode}{a.eps if a.mode == 'clip' else ''}-s{a.seed}"
os.makedirs("logs", exist_ok=True)
env, eenv = Envs(a.env, a.nenv, a.seed), Envs(a.env, 1, a.seed + 777)
ac = ActorCritic(env.nobs, env.nact, env.discrete, seed=a.seed, dt=np.float64, log_std0=a.log_std0)
opt = Adam(ac, a.lr, max_gn=a.max_gn); rng = np.random.default_rng(a.seed); norm = RunNorm(env.nobs, a.obs_norm)
beta = a.beta; N, T = a.nenv, a.T; B = N * T
run = None
if a.wandb:
    import wandb
    for mode in (os.environ.get("WANDB_MODE", "offline"), "offline", "disabled"):  # fallback chain: as set -> offline -> off
        try:
            os.environ["WANDB_MODE"] = mode
            run = wandb.init(project="papers-from-scratch", entity=os.environ.get("WANDB_ENTITY") or None, group="36_ppo", name=tag, config=vars(a),
                             settings=wandb.Settings(init_timeout=60))
            break
        except Exception as ex:
            print("wandb init failed in mode", mode, ":", repr(ex)[:150], flush=True)


def evaluate(n_eps, cap=1000):
    """greedy policy (argmax / Gaussian mean), n_eps episodes on a separate env copy."""
    rets = []
    for _ in range(n_eps):
        o, _ = eenv.envs[0].reset(seed=int(rng.integers(1 << 30))); R, d, k = 0.0, False, 0
        while not d and k < cap:
            out = ac.dist(norm(o[None].astype(np.float64)))[0]
            act = int(out.argmax()) if env.discrete else np.clip(out, env.lo, env.hi).astype(np.float32)
            o, r, te, tr, _ = eenv.envs[0].step(act); R += r; d = te or tr; k += 1
        rets.append(R)
    return rets


hist, ep_R_all, ep_L_all, stop, it, steps = [], [], [], "steps", 0, 0
while steps < a.steps:
    it += 1; tl = time.time()
    O = np.zeros((T, N, env.nobs)); A = np.zeros((T, N), np.int64) if env.discrete else np.zeros((T, N, env.nact)); LP = np.zeros((T, N))
    OUT = np.zeros((T, N, env.nact)); R = np.zeros((T, N)); TE = np.zeros((T, N)); TR = np.zeros((T, N)); TV = np.zeros((T, N)); V = np.zeros((T, N))
    ep_R, ep_L = [], []
    old_std = ac.logstd.copy()  # log-std of pi_old (fixed during the rollout)
    for t in range(T):
        norm.update(env.obs); o = norm(env.obs); O[t] = o
        out = ac.dist(o); act = ac.sample(out, rng); OUT[t] = out; A[t] = act; LP[t] = ac.logp(out, act); V[t] = ac.value(o)
        rew, te, tr, fin, dR, dL = env.step(act); R[t], TE[t], TR[t] = rew * a.rew_scale, te, tr; ep_R += dR; ep_L += dL
        if tr.any(): TV[t] = np.where(tr > 0, ac.value(norm(fin)), 0.0)
    steps += B; last = ac.value(norm(env.obs))
    adv, ret = gae(R, V, last, TE, TR, TV, a.gamma, a.lam)
    fl = lambda x: x.reshape(B, *x.shape[2:])
    Of, Af, LPf, OUTf, advf, retf = fl(O), fl(A), fl(LP), fl(OUT), fl(adv), fl(ret)
    ev = 1 - np.var(retf - fl(V)) / (np.var(retf) + 1e-12)
    kls, cfs, rmax, rmin, gns, pgs, vls, ents = [], [], -1e9, 1e9, [], [], [], []
    for ep in range(a.epochs):
        perm = rng.permutation(B)
        for s0 in range(0, B, a.mb):
            j = perm[s0:s0 + a.mb]; ad = advf[j]
            if not a.no_adv_norm: ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            d = ppo_loss(ac, Of[j], Af[j], ad, LPf[j], (OUTf[j], old_std), retf[j], a.mode, a.eps, beta, a.c1, a.c2)
            gns.append(opt.step()); kls.append(d["kl"]); cfs.append(d["clipfrac"]); pgs.append(d["pg"]); vls.append(d["vloss"]); ents.append(d["ent"])
            rmax, rmin = max(rmax, float(d["r"].max())), min(rmin, float(d["r"].min()))
    # full-batch KL after the update (paper Sec 4: d = E[KL[pi_old, pi]]), used for the adaptive beta
    d_full = ppo_loss(ac, Of, Af, np.zeros(B), LPf, (OUTf, old_std), retf, "kl", a.eps, 0.0, a.c1, 0.0)
    kl_full = d_full["kl"]
    if a.mode == "kl" and not a.kl_fixed:
        if kl_full < a.dtarg / 1.5: beta /= 2
        elif kl_full > a.dtarg * 1.5: beta *= 2
    ep_R_all += ep_R; ep_L_all += ep_L
    row = dict(step=steps, iter=it, ep_ret_mean=float(np.mean(ep_R)) if ep_R else float("nan"), ep_ret_max=float(np.max(ep_R)) if ep_R else float("nan"),
               ep_ret_min=float(np.min(ep_R)) if ep_R else float("nan"), ep_len_mean=float(np.mean(ep_L)) if ep_L else float("nan"),
               episodes=len(ep_R_all), kl_full=kl_full, kl_mean=float(np.mean(kls)), clipfrac=float(np.mean(cfs)), ratio_max=rmax, ratio_min=rmin,
               entropy=float(np.mean(ents)), pg_loss=float(np.mean(pgs)), value_loss=float(np.mean(vls)), grad_norm=float(np.mean(gns)),
               adv_mean=float(advf.mean()), adv_std=float(advf.std()), explained_var=float(ev), value_mean=float(V.mean()), beta=beta,
               logstd_mean=float(ac.logstd.mean()) if not env.discrete else float("nan"), steps_per_s=B / (time.time() - tl),
               elapsed_min=(time.time() - t0) / 60, rollout_reward_mean=float(R.mean() / a.rew_scale),
               **{f"wnorm_{n}": float(np.linalg.norm(P)) for n, P, _ in ac.params() if n.endswith(("W0", "W1", "W2"))})
    if it % a.eval_every == 0 or steps >= a.steps:
        e = evaluate(a.eval_eps); row.update(eval_ret_mean=float(np.mean(e)), eval_ret_std=float(np.std(e)))
    hist.append(row)
    if run: run.log(row, step=steps)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("wnorm")}), flush=True)
    json.dump(dict(args=vars(a), hist=hist), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
    if time.time() - t0 > dl: stop = "deadline"; break
fe = evaluate(a.final_eps)
json.dump(dict(args=vars(a), hist=hist, final_eval=fe, stop=stop), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
if not a.smoke: np.savez(f"logs/{tag}-weights.npz", **{n: P for n, P, _ in ac.params()})
print("final eval %d eps: mean %.1f std %.1f min %.1f" % (len(fe), np.mean(fe), np.std(fe), np.min(fe)))
if run:
    for k_, v_ in dict(final_eval_mean=float(np.mean(fe)), final_eval_std=float(np.std(fe)), final_eval_min=float(np.min(fe)), stop=stop).items(): run.summary[k_] = v_
    run.finish()
print("done", tag, stop, "%.1f min" % ((time.time() - t0) / 60))
