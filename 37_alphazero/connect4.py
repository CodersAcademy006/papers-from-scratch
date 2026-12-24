"""Connect-4 on bitboards (any H x W, 4 in a row). State = (pos, mask, n): pos = stones of the player TO MOVE,
mask = all stones, n = plies played. Column c uses bits c*(H+1) .. c*(H+1)+H-1, bit c*(H+1)+H is an always-empty sentinel."""
import numpy as np


class Game:
    def __init__(s, H=6, W=7):
        s.H, s.W = H, W
        s.bottom = [1 << (c * (H + 1)) for c in range(W)]
        s.top = [1 << (c * (H + 1) + H - 1) for c in range(W)]
        s.order = sorted(range(W), key=lambda c: abs(c - (W - 1) / 2))  # centre first, for the solver / minimax
        s.nbytes = (W * (H + 1) + 7) // 8
        s.cell = np.array([c * (H + 1) + r for r in range(H) for c in range(W)])  # row-major (r=0 bottom) -> bit index
        s.colmask = [((1 << H) - 1) << (c * (H + 1)) for c in range(W)]
        s.start = (0, 0, 0)

    def legal(s, st):
        m = st[1]
        return [c for c in range(s.W) if not m & s.top[c]]

    def legal_mask(s, st):
        m = st[1]
        return np.array([not m & s.top[c] for c in range(s.W)])

    def play(s, st, c):
        pos, mask, n = st
        return (pos ^ mask, mask | (mask + s.bottom[c]), n + 1)  # pos ^ mask = opponent's stones = new player to move

    def _alive4(s, p):
        H = s.H
        for d in (1, H + 1, H, H + 2):  # vertical, horizontal, two diagonals
            m = p & (p >> d)
            if m & (m >> (2 * d)):
                return True
        return False

    def value(s, st):
        """None if not terminal, else outcome for the player to move: -1 (the opponent just completed 4), 0 draw."""
        if s._alive4(st[0] ^ st[1]):
            return -1
        return 0 if st[2] == s.H * s.W else None

    def planes(s, st):
        """(2*H*W,) float: plane 0 = stones of the player to move, plane 1 = opponent stones, row-major, row 0 = bottom."""
        pos, mask, _ = st
        n = s.H * s.W
        out = np.empty(2 * n)
        for k, b in enumerate((pos, pos ^ mask)):
            bits = np.unpackbits(np.frombuffer(b.to_bytes(s.nbytes, "little"), np.uint8), bitorder="little")
            out[k * n:(k + 1) * n] = bits[s.cell]
        return out

    def mirror_planes(s, x):
        return x.reshape(2, s.H, s.W)[:, :, ::-1].reshape(-1)

    def render(s, st):
        x = s.planes(st).reshape(2, s.H, s.W)
        me, op = ("X", "O") if st[2] % 2 == 0 else ("O", "X")
        return "\n".join("".join(me if x[0, r, c] else op if x[1, r, c] else "." for c in range(s.W)) for r in range(s.H - 1, -1, -1))


def solve(game, st, memo=None):
    """Exact negamax with memo (small boards only). Value for the player to move: 1 win, 0 draw, -1 loss."""
    memo = {} if memo is None else memo
    v = game.value(st)
    if v is not None:
        return v
    key = (st[0], st[1])
    if key in memo:
        return memo[key]
    best = -1
    for c in game.order:
        if not st[1] & game.top[c]:
            best = max(best, -solve(game, game.play(st, c), memo))
            if best == 1:
                break
    memo[key] = best
    return best


def perft(game, st, depth):
    if depth == 0 or game.value(st) is not None:
        return 1
    return sum(perft(game, game.play(st, c), depth - 1) for c in game.legal(st))
