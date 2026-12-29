"""Train DQN (target net, Eq. 3) or Double DQN (Eq. 5) on CartPole-v1 / Acrobot-v1 with a numpy MLP. Offline wandb.
Every epoch measures the overestimation directly: mean max_a Q(s,a) on states the greedy policy visits, minus the discounted
return the same greedy policy actually obtains from each of those states (simulator restored to the state)."""
import argparse, json, os, time
import numpy as np
os.environ.setdefault("WANDB_MODE", "offline")
import wandb
from nn import mlp, td_loss, RMSProp
from dqn import Replay, Env, dqn_target, double_target, policy_states, true_returns

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["dqn", "ddqn"], default="dqn"); p.add_argument("--env", default="CartPole-v1")
p.add_argument("--steps", type=int, default=60000); p.add_argument("--seed", type=int, default=0)
p.add_argument("--replay", type=int, default=50000); p.add_argument("--batch", type=int, default=32)
p.add_argument("--gamma", type=float, default=0.99); p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--rho", type=float, default=0.95); p.add_argument("--rms-eps", type=float, default=1e-2)
p.add_argument("--eps0", type=float, default=1.0); p.add_argument("--eps1", type=float, default=0.05)
p.add_argument("--eps-steps", type=int, default=20000); p.add_argument("--learn-start", type=int, default=1000)
p.add_argument("--target-every", type=int, default=500)
p.add_argument("--epoch", type=int, default=4000); p.add_argument("--eval-eps", type=int, default=5)
p.add_argument("--probe-states", type=int, default=24); p.add_argument("--heldout", type=int, default=500)
p.add_argument("--probe-eps", type=int, default=1)
p.add_argument("--final-eps", type=int, default=100); p.add_argument("--deadline", type=float, default=20)
p.add_argument("--tag", default=None); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.smoke:
    a.steps, a.epoch, a.learn_start, a.replay, a.eval_eps, a.heldout, a.probe_states, a.final_eps, a.target_every = 800, 400, 100, 500, 1, 50, 6, 3, 100
    a.probe_eps = min(a.probe_eps, 2)
t0 = time.time(); dl = a.deadline * 60
short = a.env.split("-")[0].lower()
tag = a.tag or f"{short}-{a.algo}-s{a.seed}"
env, eenv, penv = Env(a.env, a.seed), Env(a.env, a.seed + 100), Env(a.env, a.seed + 200)
rng = np.random.default_rng(a.seed); nA, nO = env.n_actions, env.obs_dim
net, tgt = mlp(nO, nA, (64, 64), a.seed), mlp(nO, nA, (64, 64), a.seed)
sync = lambda: [T.__setitem__(slice(None), P) for (_, P, _), (_, T, _) in zip(net.param_list(), tgt.param_list())]
sync()
opt = RMSProp(net, a.lr, a.rho, a.rms_eps)
o = env.reset(); buf = Replay(a.replay, o.shape, o.dtype)
wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="38_double_dqn", name=tag, config=vars(a))
Q = lambda n, x: n.forward(np.asarray(x, np.float32))
greedy = lambda x: int(Q(net, x[None])[0].argmax())


def run_eval(n):
    rets = []
    for _ in range(n):
        e = eenv.reset(); R, d = 0.0, False
        while not d and time.time() - t0 < dl:
            e, r, d, _ = eenv.step(int(rng.integers(nA)) if rng.random() < 0.05 else greedy(e)); R += r
        rets.append(R)
    return rets


H, e = [], env.reset()  # fixed held-out states from a random policy (as 34_dqn)
while len(H) < a.heldout:
    e, r, d, _ = env.step(int(rng.integers(nA))); H.append(e)
    if d: e = env.reset()
H = np.stack(H); o = env.reset()
hist, ep_R, ep_ret, ep_len, ep_cnt, acts = [], 0.0, [], [], 0, np.zeros(nA)
losses, gns, tds, ys, tgap = [], [], [], [], []
tl = time.time(); ep_t = 0; stop = "steps"
for t in range(1, a.steps + 1):
    eps = max(a.eps1, a.eps0 - (a.eps0 - a.eps1) * t / a.eps_steps)
    act = int(rng.integers(nA)) if rng.random() < eps else greedy(o)
    o2, r, d, trunc = env.step(act); ep_R += r; ep_t += 1; acts[act] += 1
    buf.add(o, act, r, o2, float(d and not trunc))  # truncation is not terminal: bootstrap through the time limit
    o = o2
    if d:
        ep_ret.append(ep_R); ep_len.append(ep_t); ep_R, ep_t = 0.0, 0; ep_cnt += 1; o = env.reset()
    if t >= a.learn_start:
        S, A, R, S2, D = buf.sample(rng, a.batch)
        qt = Q(tgt, S2)
        y_dqn = dqn_target(R, D, a.gamma, qt)
        y_dbl = double_target(R, D, a.gamma, Q(net, S2), qt)
        y = y_dbl if a.algo == "ddqn" else y_dqn
        L, q = td_loss(net, S, A, y)
        gns.append(opt.step()); losses.append(L); tds.append(float(np.abs(y - q[np.arange(len(A)), A]).mean())); ys.append(float(y.mean()))
        tgap.append(float((y_dqn - y_dbl).mean()))  # how much the max-target overshoots the double target on this batch (>= 0)
        if t % a.target_every == 0: sync()
    if t % a.epoch == 0 or t == a.steps or time.time() - t0 > dl:
        qh = Q(net, H); ev = run_eval(a.eval_eps)
        po, pr = policy_states(penv, greedy, a.probe_states, max_eps=max(3, a.probe_eps), min_eps=a.probe_eps)  # states the current greedy policy visits
        qp = Q(net, po).max(1); G = true_returns(penv, greedy, pr, po, a.gamma); bias = qp - G
        row = dict(step=t, eps=eps, train_ret_mean=float(np.mean(ep_ret)) if ep_ret else float("nan"),
                   train_ret_max=float(np.max(ep_ret)) if ep_ret else float("nan"), train_ret_min=float(np.min(ep_ret)) if ep_ret else float("nan"),
                   ep_len_mean=float(np.mean(ep_len)) if ep_len else float("nan"), episodes=ep_cnt,
                   eval_ret_mean=float(np.mean(ev)), eval_ret_std=float(np.std(ev)),
                   probe_maxq=float(qp.mean()), probe_true_return=float(G.mean()), probe_bias=float(bias.mean()),
                   probe_bias_std=float(bias.std()), probe_bias_max=float(bias.max()), probe_over_frac=float((bias > 0).mean()), probe_n=len(G),
                   avg_max_q=float(qh.max(1).mean()), q_mean=float(qh.mean()), q_std=float(qh.std()), q_gap=float((qh.max(1) - qh.min(1)).mean()),
                   loss=float(np.mean(losses)) if losses else float("nan"), td_abs=float(np.mean(tds)) if tds else float("nan"),
                   grad_norm=float(np.mean(gns)) if gns else float("nan"), target_mean=float(np.mean(ys)) if ys else float("nan"),
                   target_gap_dqn_minus_ddqn=float(np.mean(tgap)) if tgap else float("nan"),
                   replay_fill=buf.n / a.replay, steps_per_s=a.epoch / max(time.time() - tl, 1e-9), act_frac_0=float(acts[0] / acts.sum()),
                   act_entropy=float(-(acts / acts.sum() * np.log(acts / acts.sum() + 1e-12)).sum()),
                   elapsed_min=(time.time() - t0) / 60, **{f"wnorm_{n}": float(np.linalg.norm(P)) for n, P, _ in net.param_list() if n.endswith("W")})
        wandb.log(row, step=t); hist.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("wnorm")}), flush=True)
        ep_ret, ep_len, losses, gns, tds, ys, tgap, acts, tl = [], [], [], [], [], [], [], np.zeros(nA), time.time()
        json.dump(dict(args=vars(a), hist=hist), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
        if time.time() - t0 > dl:
            stop = "deadline"; break
fe = run_eval(a.final_eps)  # final eval, eps=0.05
json.dump(dict(args=vars(a), hist=hist, final_eval=fe), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
if not a.smoke: np.savez(f"logs/{tag}-weights.npz", **{n: P for n, P, _ in net.param_list()})
wandb.summary.update(dict(final_eval_mean=float(np.mean(fe)), final_eval_std=float(np.std(fe)), final_eval_min=float(np.min(fe))))
wandb.summary["stop"] = stop; wandb.finish()
print("final eval %d eps: mean %.1f std %.1f min %.0f" % (len(fe), np.mean(fe), np.std(fe), np.min(fe)))
print("done", tag, stop, "%.1f min" % ((time.time() - t0) / 60))
