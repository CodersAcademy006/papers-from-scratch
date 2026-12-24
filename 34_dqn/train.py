"""Train DQN. CartPole (MLP) or Atari (paper CNN). Offline wandb. Stage timeouts via --deadline (minutes, whole run)."""
import argparse, json, os, time
import numpy as np
os.environ.setdefault("WANDB_MODE", "offline")
import wandb
from nn import mlp, paper_cnn, td_loss, RMSProp
from dqn import Replay, AtariEnv, VecEnv, greedy

p = argparse.ArgumentParser()
p.add_argument("--env", default="CartPole-v1"); p.add_argument("--steps", type=int, default=100000)
p.add_argument("--seed", type=int, default=0); p.add_argument("--no-replay", action="store_true")
p.add_argument("--replay", type=int, default=50000); p.add_argument("--batch", type=int, default=32)
p.add_argument("--gamma", type=float, default=0.99); p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--rho", type=float, default=0.95); p.add_argument("--rms-eps", type=float, default=1e-2)
p.add_argument("--eps0", type=float, default=1.0); p.add_argument("--eps1", type=float, default=0.05)
p.add_argument("--eps-steps", type=int, default=20000); p.add_argument("--learn-start", type=int, default=1000)
p.add_argument("--target-every", type=int, default=0, help="0 = paper (no target net); N = copy every N steps (2015 trick)")
p.add_argument("--epoch", type=int, default=2000); p.add_argument("--eval-eps", type=int, default=5)
p.add_argument("--heldout", type=int, default=500); p.add_argument("--deadline", type=float, default=20)
p.add_argument("--tag", default=None); p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.smoke:
    a.steps, a.epoch, a.learn_start, a.replay, a.eval_eps, a.heldout = 600, 200, 100, 500, 1, 50
t0 = time.time(); dl = a.deadline * 60
atari = a.env.startswith("ALE")
tag = a.tag or f"{'atari' if atari else 'cartpole'}-{'noreplay' if a.no_replay else 'replay'}-s{a.seed}"
mk = lambda seed: AtariEnv(a.env, seed) if atari else VecEnv(a.env, seed)
env, eenv = mk(a.seed), mk(a.seed + 100)
scale = np.float32(1 / 255 if atari else 1.0)
rng = np.random.default_rng(a.seed); nA = env.n_actions
net = paper_cnn(nA, a.seed) if atari else mlp(4, nA, (64, 64), a.seed)
tgt = None
if a.target_every:
    tgt = paper_cnn(nA, a.seed) if atari else mlp(4, nA, (64, 64), a.seed)
    for (_, P, _), (_, T, _) in zip(net.param_list(), tgt.param_list()): T[:] = P
opt = RMSProp(net, a.lr, a.rho, a.rms_eps)
o = env.reset()
cap = a.batch if a.no_replay else a.replay
buf = Replay(cap, o.shape, o.dtype)
wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="34_dqn", name=tag, config=vars(a))


def Q(n, x): return n.forward((x * scale).astype(np.float32))


def run_eval():
    rets = []
    for _ in range(a.eval_eps):
        e = eenv.reset(); R, d = 0.0, False
        while not d and time.time() - t0 < dl:
            e, r, d, _ = eenv.step(rng.integers(nA) if rng.random() < 0.05 else int(Q(net, e[None])[0].argmax())); R += r
        rets.append(R)
    return rets


# held-out states for avg max Q (Fig 2 right): collected from a random policy
H, e = [], env.reset(); stage = time.time()
while len(H) < a.heldout and time.time() - stage < 120:
    e, r, d, _ = env.step(int(rng.integers(nA))); H.append(e)
    if d: e = env.reset()
H = np.stack(H); o = env.reset()
hist, ep_R, ep_ret, ep_len, ep_cnt, acts = [], 0.0, [], [], 0, np.zeros(nA)
losses, gns, tds, ys, qm = [], [], [], [], []
tl = time.time(); ep_t = 0; stop = "steps"
for t in range(1, a.steps + 1):
    eps = max(a.eps1, a.eps0 - (a.eps0 - a.eps1) * t / a.eps_steps)
    act = int(rng.integers(nA)) if rng.random() < eps else int(Q(net, o[None])[0].argmax())
    o2, r, d, trunc = env.step(act); ep_R += r; ep_t += 1; acts[act] += 1
    buf.add(o, act, float(np.sign(r)), o2, float(d and not trunc))
    o = o2
    if d:
        ep_ret.append(ep_R); ep_len.append(ep_t); ep_R, ep_t = 0.0, 0; ep_cnt += 1; o = env.reset()
    if t >= a.learn_start:
        if a.no_replay:  # ablation: learn from the single newest transition only
            k = (buf.i - 1) % cap; S, A, R, S2, D = buf.S[k:k + 1], buf.A[k:k + 1], buf.R[k:k + 1], buf.S2[k:k + 1], buf.D[k:k + 1]
        else:
            S, A, R, S2, D = buf.sample(rng, a.batch)
        y = R + a.gamma * (1 - D) * Q(tgt or net, S2).max(1)
        L, q = td_loss(net, (S * scale).astype(np.float32), A, y)
        gns.append(opt.step()); losses.append(L); tds.append(float(np.abs(y - q[np.arange(len(A)), A]).mean())); ys.append(float(y.mean()))
        if tgt is not None and t % a.target_every == 0:
            for (_, P, _), (_, T, _) in zip(net.param_list(), tgt.param_list()): T[:] = P
    if t % a.epoch == 0 or t == a.steps or time.time() - t0 > dl:
        qh = Q(net, H); ev = run_eval()
        row = dict(step=t, eps=eps, train_ret_mean=float(np.mean(ep_ret)) if ep_ret else float("nan"),
                   train_ret_max=float(np.max(ep_ret)) if ep_ret else float("nan"), train_ret_min=float(np.min(ep_ret)) if ep_ret else float("nan"),
                   train_ret_std=float(np.std(ep_ret)) if ep_ret else float("nan"), ep_len_mean=float(np.mean(ep_len)) if ep_len else float("nan"),
                   episodes=ep_cnt, eval_ret_mean=float(np.mean(ev)), eval_ret_std=float(np.std(ev)),
                   avg_max_q=float(qh.max(1).mean()), q_mean=float(qh.mean()), q_std=float(qh.std()), q_gap=float((qh.max(1) - qh.min(1)).mean()),
                   loss=float(np.mean(losses)) if losses else float("nan"), td_abs=float(np.mean(tds)) if tds else float("nan"),
                   grad_norm=float(np.mean(gns)) if gns else float("nan"), target_mean=float(np.mean(ys)) if ys else float("nan"),
                   replay_fill=buf.n / cap, steps_per_s=a.epoch / max(time.time() - tl, 1e-9), act_frac_0=float(acts[0] / acts.sum()),
                   act_entropy=float(-(acts / acts.sum() * np.log(acts / acts.sum() + 1e-12)).sum()),
                   elapsed_min=(time.time() - t0) / 60, **{f"wnorm_{n}": float(np.linalg.norm(P)) for n, P, _ in net.param_list() if n.endswith("W")})
        wandb.log(row, step=t); hist.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("wnorm")}), flush=True)
        ep_ret, ep_len, losses, gns, tds, ys, acts, tl = [], [], [], [], [], [], np.zeros(nA), time.time()
        json.dump(dict(args=vars(a), hist=hist), open(f"logs/{tag}{'-smoke' if a.smoke else ''}.json", "w"))
        if time.time() - t0 > dl:
            stop = "deadline"; break
if not atari and not a.smoke:  # final eval, many episodes, eps=0.05
    a.eval_eps = 100; fe = run_eval()
    json.dump(dict(args=vars(a), hist=hist, final_eval=fe), open(f"logs/{tag}.json", "w"))
    np.savez(f"logs/{tag}-weights.npz", **{n: P for n, P, _ in net.param_list()})
    wandb.summary.update(final_eval_mean=float(np.mean(fe)), final_eval_std=float(np.std(fe)), final_eval_min=float(np.min(fe)))
    print("final eval 100 eps: mean %.1f std %.1f min %.0f" % (np.mean(fe), np.std(fe), np.min(fe)))
wandb.summary["stop"] = stop; wandb.finish()
print("done", tag, stop, "%.1f min" % ((time.time() - t0) / 60))
