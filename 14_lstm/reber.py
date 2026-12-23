"""Embedded Reber grammar (Figs 3-4). Symbols B T P S X V E, one-hot over 7."""
import numpy as np
SYM = "BTPSXVE"
# state -> list of (symbol, next_state); state 5 = end (E)
G = {0: [("T", 1), ("P", 2)], 1: [("S", 1), ("X", 3)], 2: [("T", 2), ("V", 4)],
     3: [("X", 2), ("S", 5)], 4: [("P", 3), ("V", 5)]}


def reber(rng):
    s, st = ["B"], 0
    while st != 5:
        sym, st = G[st][rng.integers(2)]
        s.append(sym)
    s.append("E")
    return s


def embedded(rng):
    k = "T" if rng.random() < 0.5 else "P"
    return ["B", k] + reber(rng) + [k, "E"]


def valid_next(prefix):
    """legal next symbols after `prefix` (a prefix of an embedded string)"""
    n = len(prefix)
    if n == 1: return {"T", "P"}
    if n == 2: return {"B"}
    k = prefix[1]
    st = 0  # walk inner Reber grammar from its B (prefix[2])
    for sym in prefix[3:]:
        if st == 5:
            # sym must be the inner E; then k, then outer E follow
            break
        st = [nx for sy, nx in G[st] if sy == sym][0]
    done_inner = prefix[2:].count("E") >= 1
    if not done_inner:
        return {"E"} if st == 5 else {sy for sy, _ in G[st]}
    after = prefix[2:].index("E") + 3  # index just past inner E
    if n == after: return {k}
    return {"E"}


def make_set(n, rng, exclude=()):
    seen, out = set(exclude), []
    while len(out) < n:
        s = embedded(rng)
        t = "".join(s)
        if t in seen: continue
        seen.add(t); out.append(s)
    return out


def onehot(seq):
    return np.eye(7)[[SYM.index(c) for c in seq]]
