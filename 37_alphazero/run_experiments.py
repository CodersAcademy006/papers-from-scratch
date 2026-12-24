"""AlphaZero on Connect-4 (6x7): self-play -> replay buffer -> train net -> evaluate, per iteration. Configs ablate MCTS sims and root noise.
  python run_experiments.py --tag local --iters 12 ...        real run
  python run_experiments.py --smoke                           every code path (self-play, train, all 3 baselines, Elo, wandb, figures), seconds
Every (config, seed) job is one process-pool task; wandb project papers-from-scratch group 37_alphazero. The deadline is checked inside
the self-play search loop, the train loop and the eval match loop, so a stuck/slow run ends itself and still writes its logs."""
import argparse, json, os, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIGS = {  # name -> (sims, noise)
    "sims50": (50, True), "sims25": (25, True), "sims100": (100, True), "sims50_nonoise": (50, False),
}


def log_wandb(run, d):
    if run:
        try:
            run.log(d)
        except Exception as e:
            print("wandb log failed:", repr(e)[:100], flush=True)


def baselines(game, a):
    from players import random_player, rollout_player, minimax_player
    return {"random": random_player(game), "rollout": rollout_player(game, a["rollout_sims"]), "minimax4": minimax_player(game, 4)}


def baseline_elo(a, deadline):
    """Round robin among the fixed baselines, once per tag, shared by every job so every Elo curve uses the same anchors."""
    from connect4 import Game
    from players import match
    game, rng, res = Game(), np.random.default_rng(12345), {}
    b = baselines(game, a)
    for x, y in (("rollout", "random"), ("minimax4", "random"), ("minimax4", "rollout")):
        res[(x, y)] = match(game, b[x], b[y], a["anchor_games"], rng, deadline)
        print(f"anchor {x} vs {y}: W/D/L {res[(x, y)]}", flush=True)
    return res


def run_one(job):
    cfg, seed, a, anchors, deadline = job
    deadline = min(deadline, time.time() + a["job_min"] * 60)  # a job that starts late in a wave still gets at most job_min
    from connect4 import Game
    from nn import Net, Adam
    from mcts import self_play_game
    from players import az_player, rawnet_player, match, fit_elo
    sims, noise = CONFIGS[cfg]
    game, rng = Game(), np.random.default_rng(1000 * seed + 7)
    net = Net(seed=seed); opt = Adam(net, lr=a["lr"])
    base = baselines(game, a)
    run = None
    if not a["no_wandb"]:
        try:
            import wandb
            run = wandb.init(project="papers-from-scratch", group="37_alphazero", job_type=cfg, name=f"{a['tag']}-{cfg}-s{seed}", reinit=True,
                             config=dict(paper="1712.01815", config=cfg, seed=seed, sims=sims, dirichlet=noise, **a), settings=wandb.Settings(init_timeout=90))
        except Exception as e:
            print("wandb init failed, continuing without:", repr(e)[:200], flush=True)
    buf = deque(maxlen=a["buffer"])
    hist, T0, games_played = [], time.time(), 0
    anchor_res = {tuple(k.split("|")): tuple(v) for k, v in anchors.items()}
    for it in range(1, a["iters"] + 1):
        if time.time() > deadline:
            print(f"[{cfg} s{seed}] deadline before iteration {it}, stopping", flush=True); break
        t0 = time.time(); plies, p1w, draws, rq = [], 0, 0, []
        for _ in range(a["games"]):
            if time.time() > deadline:
                break
            smp, info = self_play_game(game, net, sims, rng, noise=noise, alpha=a["alpha"], eps=0.25, c_puct=a["c_puct"], deadline=deadline)
            buf.extend(smp); plies.append(info["plies"]); rq.append(info["root_q"]); games_played += 1
            p1w += info["p1_result"] == 1; draws += info["p1_result"] == 0
        t_sp = time.time() - t0; t0 = time.time()
        if len(buf) < a["batch"]:
            break
        parts = dict(value=[], policy=[], l2=[], entropy=[]); gn = []
        for _ in range(a["steps"]):
            if time.time() > deadline:
                break
            idx = rng.integers(len(buf), size=a["batch"])
            X = np.stack([buf[i][0] for i in idx]); pi = np.stack([buf[i][1] for i in idx]); z = np.array([buf[i][2] for i in idx])
            tot, pr, g = net.loss_grads(X, pi, z, a["l2"])
            gn.append(float(np.sqrt(sum((v ** 2).sum() for v in g.values())))); opt.step(g)
            for k in parts:
                parts[k].append(float(pr[k]))
        t_tr = time.time() - t0; t0 = time.time()
        # evaluation every eval_every iterations (and the last): AZ player (same sims, no noise, greedy) vs the three baselines, colours alternate
        ev = {}
        if it % a["eval_every"] == 0 or it == a["iters"]:
            er = {name: match(game, az_player(game, net, sims, a["c_puct"]), p, a["eval_games"], rng, deadline) for name, p in base.items()}
            raw = match(game, rawnet_player(game, net), base["random"], a["eval_games"], rng, deadline)
            if time.time() <= deadline:  # a match cut short by the deadline would give a biased rate, so drop that evaluation
                wr = {k: (w + d / 2) / max(w + d + l, 1) for k, (w, d, l) in er.items()}
                results = dict(anchor_res); results.update({("az", k): v for k, v in er.items()})
                elo = fit_elo(["random", "rollout", "minimax4", "az"], results)
                ev = dict(winrate_random=wr["random"], winrate_rollout=wr["rollout"], winrate_minimax4=wr["minimax4"],
                          winrate_rawnet_random=(raw[0] + raw[1] / 2) / max(sum(raw), 1), elo=elo["az"], elo_rollout=elo["rollout"], elo_minimax4=elo["minimax4"],
                          wdl={k: list(v) for k, v in er.items()})
        t_ev = time.time() - t0
        X = np.stack([buf[i][0] for i in rng.integers(len(buf), size=min(512, len(buf)))])
        lg, v, _ = net.forward(X)
        rec = dict(iter=it, games=games_played, buffer=len(buf), loss_value=float(np.mean(parts["value"])), loss_policy=float(np.mean(parts["policy"])),
                   loss_l2=float(np.mean(parts["l2"])), policy_entropy=float(np.mean(parts["entropy"])), grad_norm=float(np.mean(gn)),
                   avg_plies=float(np.mean(plies)), p1_win_frac=p1w / max(len(plies), 1), draw_frac=draws / max(len(plies), 1),
                   selfplay_root_q=float(np.mean(rq)), net_value_mean=float(v.mean()), net_value_abs=float(np.abs(v).mean()),
                   t_selfplay=t_sp, t_train=t_tr, t_eval=t_ev, positions_per_s=len(plies) * 2 * np.mean(plies) / max(t_sp, 1e-9) if plies else 0.0,
                   elapsed_min=(time.time() - T0) / 60, **ev)
        hist.append(rec)
        if run:
            import wandb
            d = {k: v_ for k, v_ in rec.items() if k != "wdl"}
            d["value_pred_hist"] = wandb.Histogram(v); d["policy_logit_hist"] = wandb.Histogram(lg.ravel()); d["W0_hist"] = wandb.Histogram(net.p["W0"].ravel())
            log_wandb(run, d)
        e = rec.get("winrate_random")
        print(f"[{cfg} s{seed}] it {it:3d} g {games_played:4d} buf {len(buf):6d} Lv {rec['loss_value']:.3f} Lp {rec['loss_policy']:.3f} "
              + (f"wr rand {e:.2f} roll {rec['winrate_rollout']:.2f} mm4 {rec['winrate_minimax4']:.2f} elo {rec['elo']:.0f} " if ev else "(no eval) ")
              + f"({t_sp:.0f}s sp {t_tr:.0f}s tr {t_ev:.0f}s ev, {rec['elapsed_min']:.1f}m)", flush=True)
    (HERE / "logs").mkdir(exist_ok=True)
    np.savez(HERE / "logs" / f"{a['tag']}_{cfg}_s{seed}_weights.npz", **net.p)
    json.dump(dict(cfg=cfg, seed=seed, sims=sims, noise=noise, args=a, history=hist), open(HERE / "logs" / f"{a['tag']}_{cfg}_s{seed}.json", "w"))
    if run:
        last = [r for r in hist if "elo" in r]
        for k in ("winrate_random", "winrate_rollout", "winrate_minimax4", "elo"):
            if last:
                run.summary[k] = last[-1][k]
        run.finish()
    return dict(cfg=cfg, seed=seed, iters=len(hist), final=([r for r in hist if "elo" in r] or [None])[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS)); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--iters", type=int, default=12); ap.add_argument("--games", type=int, default=16); ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--buffer", type=int, default=30000); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=1e-4); ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--c-puct", dest="c_puct", type=float, default=1.5)
    ap.add_argument("--eval-games", dest="eval_games", type=int, default=10); ap.add_argument("--rollout-sims", dest="rollout_sims", type=int, default=100)
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=1)
    ap.add_argument("--anchor-games", dest="anchor_games", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--tag", default="local"); ap.add_argument("--deadline-min", type=float, default=1e9)
    ap.add_argument("--job-min", type=float, default=1e9, help="cap on one (config, seed) job")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.tag, args.iters, args.games, args.steps, args.batch, args.eval_games, args.anchor_games, args.eval_every = "smoke", 3, 2, 5, 32, 2, 2, 2
        args.rollout_sims = 20
    a = {k: v for k, v in vars(args).items() if k not in ("configs", "seeds", "seed0", "jobs", "deadline_min", "smoke")}
    a["job_min"] = args.job_min
    T0 = time.time(); deadline = T0 + args.deadline_min * 60
    (HERE / "logs").mkdir(exist_ok=True)
    anch = baseline_elo(a, min(deadline, T0 + 20 * 60))
    anchors = {f"{x}|{y}": list(v) for (x, y), v in anch.items()}
    json.dump(anchors, open(HERE / "logs" / f"{args.tag}_anchors.json", "w"))
    jobs = [(c, s, a, anchors, deadline) for s in range(args.seed0, args.seed0 + args.seeds) for c in args.configs.split(",")]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            res = [f.result() for f in [ex.submit(run_one, j) for j in jobs]]
    else:
        res = [run_one(j) for j in jobs]
    json.dump(res, open(HERE / "logs" / f"{args.tag}_results.json", "w"), indent=1, default=float)
    try:
        import figures
        figures.make(args.tag)
    except Exception as e:
        print("figures failed:", repr(e), flush=True)
    print(f"done in {(time.time() - T0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
