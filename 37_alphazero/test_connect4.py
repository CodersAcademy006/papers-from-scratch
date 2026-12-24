"""Rules check: bitboard Connect-4 vs an independent naive 2D-array implementation (perft, random playouts, exact solver values on small boards)."""
import json
import sys
import time
import numpy as np
from connect4 import Game, solve, perft


class Naive:
    """Plain list-of-lists Connect-4. Board cell 0 empty, 1/2 players, rows[0] = bottom. Win by scanning every line of 4."""
    def __init__(s, H, W):
        s.H, s.W = H, W

    def start(s):
        return (tuple(tuple([0] * s.W) for _ in range(s.H)), 0)  # (board, plies)

    def legal(s, st):
        return [c for c in range(s.W) if st[0][s.H - 1][c] == 0]

    def play(s, st, c):
        b = [list(r) for r in st[0]]
        r = next(r for r in range(s.H) if b[r][c] == 0)
        b[r][c] = 1 + st[1] % 2
        return (tuple(tuple(x) for x in b), st[1] + 1)

    def winner(s, st):
        b = st[0]
        for r in range(s.H):
            for c in range(s.W):
                p = b[r][c]
                if not p:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    if all(0 <= r + k * dr < s.H and 0 <= c + k * dc < s.W and b[r + k * dr][c + k * dc] == p for k in range(4)):
                        return p
        return 0

    def value(s, st):  # for the player to move
        w = s.winner(st)
        if w:
            return 1 if w == 1 + st[1] % 2 else -1
        return 0 if st[1] == s.H * s.W else None


def naive_solve(nv, st, memo):
    v = nv.value(st)
    if v is not None:
        return v
    if st in memo:
        return memo[st]
    memo[st] = max(-naive_solve(nv, nv.play(st, c), memo) for c in nv.legal(st))
    return memo[st]


def naive_perft(nv, st, d):
    if d == 0 or nv.value(st) is not None:
        return 1
    return sum(naive_perft(nv, nv.play(st, c), d - 1) for c in nv.legal(st))


def run():
    g, nv = Game(6, 7), Naive(6, 7)
    known = [1, 7, 49, 343, 2401, 16807, 117649]  # no 4-in-row is possible before ply 7, so 7^d exactly
    got = [perft(g, g.start, d) for d in range(7)]
    assert got == known, (got, known)
    t = time.time(); p7 = perft(g, g.start, 7)
    print(f"perft(7) bitboard {p7} < 7^7 = {7 ** 7} ({time.time() - t:.0f}s); ply 7 is the first ply where a (vertical) win exists")
    assert p7 < 7 ** 7
    out = {"perft": dict(d0_6=got, d7_bitboard=p7, small=[])}
    for H, W, d in ((4, 4, 8), (4, 5, 7), (5, 4, 7)):  # deep enough that wins and draws-by-line occur; naive scan is the reference
        a, b = perft(Game(H, W), (0, 0, 0), d), naive_perft(Naive(H, W), Naive(H, W).start(), d)
        print(f"perft({d}) on {H}x{W}: bitboard {a} naive {b}")
        assert a == b
        out["perft"]["small"].append(dict(H=H, W=W, depth=d, bitboard=a, naive=b))
    rng, n_games, plies = np.random.default_rng(0), 3000, 0
    for _ in range(n_games):  # random playouts: same terminal outcome and length at every ply
        a, b = g.start, nv.start()
        while True:
            va, vb = g.value(a), nv.value(b)
            assert va == vb, (va, vb)
            assert g.legal(a) == nv.legal(b) or va is not None
            if va is not None:
                break
            c = int(rng.choice(g.legal(a))); a, b = g.play(a, c), nv.play(b, c); plies += 1
    print(f"{n_games} random playouts, {plies} plies, value and legal moves identical at every ply")
    out["random_playouts"] = dict(games=n_games, plies=plies)
    out["solver"] = {}
    for H, W in ((4, 4), (3, 5), (5, 3)):
        gs, ns = Game(H, W), Naive(H, W)
        t = time.time(); a = solve(gs, gs.start); b = naive_solve(ns, ns.start(), {})
        print(f"solver {H}x{W}: bitboard {a} naive {b} ({time.time() - t:.1f}s)  (1 = first player wins, 0 draw, -1 second wins)")
        assert a == b
        out["solver"][f"{H}x{W}"] = a
    x = g.planes(g.play(g.play(g.start, 0), 6))  # X in col 0, O in col 6; X to move
    assert x.reshape(2, 6, 7)[0, 0, 0] == 1 and x.reshape(2, 6, 7)[1, 0, 6] == 1 and x.sum() == 2
    assert np.array_equal(g.mirror_planes(g.mirror_planes(x)), x) and g.mirror_planes(x).reshape(2, 6, 7)[0, 0, 6] == 1
    print("planes + mirror ok")
    return out


def test_connect4():
    run()


if __name__ == "__main__":
    json.dump(run(), open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else run()
    print("PASS test_connect4")
