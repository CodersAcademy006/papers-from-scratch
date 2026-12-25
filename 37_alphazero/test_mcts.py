"""MCTS backup-sign and search sanity tests with hand-made evaluators (no network)."""
import numpy as np
from connect4 import Game
from mcts import Node, backup, search, visit_policy, select


def test_backup_signs():
    # chain root -> a -> b, leaf value +0.7 for the player to move at the leaf (b's mover). b was reached from a's mover by one move.
    mk = lambda: Node(None, np.ones(2) / 2, np.ones(2, bool))
    root, mid = mk(), mk()
    backup([(root, 0), (mid, 1)], 0.7)
    assert mid.N[1] == 1 and mid.W[1] == -0.7, "edge into the leaf: leaf mover is happy, so the parent mover is unhappy"
    assert root.N[0] == 1 and root.W[0] == 0.7, "two plies up the sign is back to +"
    backup([(root, 0)], -1.0)  # leaf mover has lost -> parent mover wins
    assert root.W[0] == 0.7 + 1.0 and root.N[0] == 2


def test_forced_win_and_block():
    g = Game(6, 7)
    uni = lambda st: (g.legal_mask(st) / g.legal_mask(st).sum(), 0.0)  # uniform prior, value 0 evaluator
    rng = np.random.default_rng(0)
    # X (to move) has three in column 3, O has stones in col 0,0,... -> X wins by playing col 3
    st = g.start
    for c in (3, 0, 3, 0, 3, 1):
        st = g.play(st, c)  # X: 3,3,3  O: 0,0,1 ; X to move
    root = search(g, uni, st, 200, rng, noise=False)
    assert int(np.argmax(root.N)) == 3, root.N
    assert root.W[3] / root.N[3] > 0.95, "winning move must back up Q -> +1 at the root"
    # now O to move after a dummy: O must block col 3. X has 3 in col 3, O to move
    st2 = g.play(g.play(g.play(g.play(g.play(g.start, 3), 0), 3), 0), 3)  # X:3,3,3  O:0,0 ; O to move
    root2 = search(g, uni, st2, 300, rng, noise=False)
    assert int(np.argmax(root2.N)) == 3, root2.N  # block
    qs = root2.W / np.maximum(root2.N, 1)
    # a non-blocking move lets X win next ply: its Q must be negative and below the block's Q (sign check through 2 plies)
    assert qs[1] < 0 and qs[1] < qs[3] and root2.N[1] > 0, (qs, root2.N)


def test_noise_and_temperature():
    g = Game(6, 7)
    uni = lambda st: (g.legal_mask(st) / 7.0, 0.0)
    rng = np.random.default_rng(1)
    a = search(g, uni, g.start, 1, rng, noise=False); b = search(g, uni, g.start, 1, rng, noise=True)
    assert np.allclose(a.P, 1 / 7) and not np.allclose(b.P, 1 / 7) and abs(b.P.sum() - 1) < 1e-12
    full = g.play(g.start, 0)
    for _ in range(5):
        full = g.play(full, 0)  # column 0 full (6 stones)
    r = search(g, uni, full, 5, rng, noise=True)
    assert r.P[0] == 0 and r.N[0] == 0, "noise must not leak onto illegal moves"
    n = np.array([1., 2., 5., 0., 0., 0., 2.]); fake = Node(None, None, np.ones(7, bool)); fake.N = n
    assert np.allclose(visit_policy(fake, 1.0), n / n.sum()) and visit_policy(fake, 0.0)[2] == 1.0


if __name__ == "__main__":
    for f in (test_backup_signs, test_forced_win_and_block, test_noise_and_temperature):
        f(); print("PASS", f.__name__)
