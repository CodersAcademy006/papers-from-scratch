"""PUCT MCTS (paper: select a = argmax Q + c P sqrt(sum N) / (1 + N), expand with the net, back up the value with a sign flip per ply),
Dirichlet root noise, temperature, and self-play data generation with the left-right mirror augmentation."""
import time
import numpy as np


class Node:
    __slots__ = ("state", "P", "N", "W", "ch", "legal", "tv")

    def __init__(s, state, P, legal, tv=None):
        s.state, s.P, s.legal, s.tv = state, P, legal, tv
        n = 0 if legal is None else len(legal)  # terminal nodes carry no edges
        s.N = np.zeros(n); s.W = np.zeros(n); s.ch = {}


def net_evaluator(game, net):
    """state -> (priors over legal moves renormalised (illegal = 0), value for the player to move)."""
    def ev(st):
        logits, v = net.predict(game.planes(st))
        legal = game.legal_mask(st)
        e = np.where(legal, np.exp(logits - logits[legal].max()), 0.0)
        return e / e.sum(), v
    return ev


def backup(path, v):
    """path = [(node, action), ...] root first; v = value of the LEAF for the player to move at the leaf.
    Each edge stores value for the player to move at its own node, so the sign flips once per ply going up."""
    for node, a in reversed(path):
        v = -v
        node.N[a] += 1; node.W[a] += v


def select(node, c_puct):
    n = node.N.sum()
    q = node.W / np.maximum(node.N, 1)  # Q = 0 for unvisited edges, as in AlphaGo Zero
    u = c_puct * node.P * np.sqrt(max(n, 1.0)) / (1 + node.N)  # sqrt(max(sum N, 1)) so the first simulation already follows the prior
    return int(np.argmax(np.where(node.legal, q + u, -np.inf)))


def search(game, ev, state, sims, rng, c_puct=1.5, noise=True, alpha=1.0, eps=0.25, deadline=None):
    P, _ = ev(state)
    legal = game.legal_mask(state)
    if noise:  # Dirichlet noise on the root priors over legal moves only
        d = np.zeros(len(P)); d[legal] = rng.dirichlet([alpha] * int(legal.sum()))
        P = (1 - eps) * P + eps * d
    root = Node(state, P, legal)
    for i in range(sims):
        if deadline is not None and i % 8 == 0 and time.time() > deadline:
            break
        node, path = root, []
        while True:
            a = select(node, c_puct)
            path.append((node, a))
            ch = node.ch.get(a)
            if ch is None:
                s2 = game.play(node.state, a)
                tv = game.value(s2)
                if tv is None:
                    p2, v = ev(s2)
                    ch = Node(s2, p2, game.legal_mask(s2))
                else:
                    v = tv; ch = Node(s2, None, None, tv)
                node.ch[a] = ch
                break
            if ch.tv is not None:
                v = ch.tv; break
            node = ch
        backup(path, v)
    return root


def visit_policy(root, tau):
    n = root.N
    if tau < 1e-3:
        pi = np.zeros_like(n); pi[int(np.argmax(n))] = 1.0
        return pi
    x = n ** (1.0 / tau)
    return x / x.sum()


def self_play_game(game, net, sims, rng, noise=True, alpha=1.0, eps=0.25, c_puct=1.5, temp_moves=10, deadline=None):
    """One self-play game. Returns (samples, info); sample = (planes, pi, z) with z the outcome for the player to move at that state."""
    ev = net_evaluator(game, net)
    st, hist, rootq = game.start, [], []
    while True:
        tv = game.value(st)
        if tv is not None:
            break
        root = search(game, ev, st, sims, rng, c_puct, noise, alpha, eps, deadline)
        pi = visit_policy(root, 1.0)  # training target = visit proportions (tau = 1)
        hist.append((game.planes(st), pi))
        rootq.append(root.W.sum() / max(root.N.sum(), 1))
        mv = rng.choice(len(pi), p=pi) if len(hist) <= temp_moves else int(np.argmax(root.N))  # tau 1 for 10 plies, then greedy
        st = game.play(st, mv)
    # tv is for the player to move at the terminal state; walk back flipping the sign each ply
    samples, z = [], tv
    for x, pi in reversed(hist):
        z = -z
        samples.append((x, pi, z))
        samples.append((game.mirror_planes(x), pi[::-1].copy(), z))  # Connect-4's only symmetry: left-right mirror
    first_player_result = 1.0 if (tv == -1 and st[2] % 2 == 1) else (-1.0 if tv == -1 else 0.0)  # +1 = player 1 won
    return samples, dict(plies=len(hist), p1_result=first_player_result, root_q=float(np.mean(rootq)))
