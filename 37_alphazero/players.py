"""Opponents (random, plain UCT with random rollouts, minimax depth 4), match play, and a Bradley-Terry Elo fit.
A player is a function (state, rng) -> column."""
import math
import time
import numpy as np
from mcts import net_evaluator, search


def random_player(game):
    return lambda st, rng: game.legal(st)[rng.integers(len(game.legal(st)))]


def az_player(game, net, sims, c_puct=1.5):
    ev = net_evaluator(game, net)
    return lambda st, rng: int(np.argmax(search(game, ev, st, sims, rng, c_puct, noise=False).N))


def rawnet_player(game, net):
    ev = net_evaluator(game, net)
    return lambda st, rng: int(np.argmax(ev(st)[0]))


def rollout_player(game, sims=100, c=1.4):
    """Plain UCT: UCB1 selection, one expansion per simulation, uniform-random rollout to the end, no network."""
    def rollout(st, rng):
        while True:
            v = game.value(st)
            if v is not None:
                return v  # for the player to move at st
            lg = game.legal(st)
            st = game.play(st, lg[rng.integers(len(lg))])

    def play(st, rng):
        tree = {}  # state -> [N per move, W per move, legal list]
        for _ in range(sims):
            s, path = st, []
            while True:
                v = game.value(s)
                if v is not None:
                    break
                if s not in tree:
                    lg = game.legal(s); tree[s] = [np.zeros(game.W), np.zeros(game.W), lg]
                    v = rollout(s, rng); break
                N, W, lg = tree[s]
                un = [a for a in lg if N[a] == 0]
                if un:
                    a = un[rng.integers(len(un))]
                else:
                    tot = math.log(N.sum())
                    a = max(lg, key=lambda a: W[a] / N[a] + c * math.sqrt(tot / N[a]))
                path.append((N, W, a)); s = game.play(s, a)
            for N, W, a in reversed(path):
                v = -v; N[a] += 1; W[a] += v
        N = tree[st][0] if st in tree else np.ones(game.W)
        return int(np.argmax(np.where(game.legal_mask(st), N + rng.random(game.W) * 1e-3, -1)))
    return play


def minimax_player(game, depth=4):
    """Negamax + alpha-beta, depth plies, centre-weighted heuristic at the horizon, random tie-break at the root."""
    wcol = [3 + min(c, game.W - 1 - c) for c in range(game.W)]  # column weights 3,4,5,6,5,4,3 on 7 columns

    def heur(st):
        pos, mask, _ = st
        opp = pos ^ mask
        return sum(wcol[c] * ((pos & game.colmask[c]).bit_count() - (opp & game.colmask[c]).bit_count()) for c in range(game.W))

    def nm(st, d, a, b):
        v = game.value(st)
        if v is not None:
            return v * 1000
        if d == 0:
            return heur(st)
        best = -10 ** 9
        for c in game.order:
            if not st[1] & game.top[c]:
                best = max(best, -nm(game.play(st, c), d - 1, -b, -a))
                a = max(a, best)
                if a >= b:
                    break
        return best

    def play(st, rng):
        sc = {c: -nm(game.play(st, c), depth - 1, -10 ** 9, 10 ** 9) for c in game.legal(st)}
        m = max(sc.values())
        return rng.choice([c for c, s in sc.items() if s == m])
    return play


def play_game(game, p1, p2, rng):
    """Returns +1 if p1 (moving first) wins, -1 if p2 wins, 0 draw."""
    st, ps = game.start, (p1, p2)
    while True:
        v = game.value(st)
        if v is not None:
            if v == 0:
                return 0
            return 1 if st[2] % 2 == 1 else -1  # last mover won
        st = game.play(st, ps[st[2] % 2](st, rng))


def match(game, f, g, n, rng, deadline=None):
    """f vs g over n games, f starts the even ones. Returns (wins, draws, losses) of f; stops early at the deadline."""
    w = d = l = 0
    for i in range(n):
        if deadline is not None and time.time() > deadline:
            break
        r = play_game(game, f, g, rng) if i % 2 == 0 else -play_game(game, g, f, rng)
        w, d, l = w + (r == 1), d + (r == 0), l + (r == -1)
    return w, d, l


def fit_elo(names, results, anchor="random", iters=3000, lr=0.5):
    """Bradley-Terry maximum likelihood. results[(a, b)] = (w, d, l) of a vs b. Score = w + d/2. One pseudo-game (half win, half loss)
    per pair keeps a 100 percent record finite. anchor gets Elo 0. Returns {name: elo}."""
    idx = {n: i for i, n in enumerate(names)}
    th = np.zeros(len(names))
    pairs = [(idx[a], idx[b], w + d / 2 + 0.5, w + d + l + 1) for (a, b), (w, d, l) in results.items() if a in idx and b in idx and w + d + l > 0]
    for _ in range(iters):
        g = np.zeros_like(th)
        for i, j, s, n in pairs:
            p = 1 / (1 + math.exp(-(th[i] - th[j])))
            g[i] += s - n * p; g[j] -= s - n * p
        th += lr * g / max(1, len(pairs))
        th -= th[idx[anchor]]
    return {n: float(400 / math.log(10) * th[i]) for n, i in idx.items()}
