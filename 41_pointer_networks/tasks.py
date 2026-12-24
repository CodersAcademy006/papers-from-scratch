"""The paper's algorithmic tasks, generated from the paper's own specification (points uniform in [0,1]^2), with exact labels.
 hull  convex hull as indices, counter-clockwise starting at the leftmost point, then END   (Sec 4.1, exact: monotone chain)
 sort  indices of the n reals in ascending order, then END                                  (exact: argsort)
 tsp   shortest closed tour through n points, as indices, starting at city 1, then END      (Sec 4.3, exact: brute force over all (n-1)!/2 tours)
Input rows are (a, b, flag); row 0 is the END token [0,0,1]; point i is row i. Output ids are row numbers (1..n), 0 = END."""
import itertools
import numpy as np


def hull_ccw(P):  # Andrew monotone chain; returns indices ccw from the leftmost point
    o = np.lexsort((P[:, 1], P[:, 0])); cr = lambda a, b, c: (P[b, 0] - P[a, 0]) * (P[c, 1] - P[a, 1]) - (P[b, 1] - P[a, 1]) * (P[c, 0] - P[a, 0])
    def half(seq):
        h = []
        for i in seq:
            while len(h) >= 2 and cr(h[-2], h[-1], i) <= 0: h.pop()
            h.append(i)
        return h
    return half(o)[:-1] + half(o[::-1])[:-1]


_perms = {}
def tsp_perms(n):  # all tours that start at 0, with first neighbour < last neighbour (removes the direction symmetry)
    if n not in _perms:
        a = np.array([(0,) + q for q in itertools.permutations(range(1, n)) if q[0] < q[-1]], int) if n > 2 else np.array([[0, 1]])
        _perms[n] = a
    return _perms[n]


def tsp_exact(P):  # P (B,n,2) -> best tour (B,n) and its length (B,)
    B, n, _ = P.shape; D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1); Pm = tsp_perms(n); nxt = np.roll(Pm, -1, 1)
    best = np.zeros((B, n), int); bl = np.zeros(B)
    for s in range(0, B, 32):  # chunks of 32 keep the (chunk, perms, n) gather small
        ln = D[s:s + 32, Pm, nxt].sum(2); k = ln.argmin(1); best[s:s + 32] = Pm[k]; bl[s:s + 32] = ln[np.arange(len(k)), k]
    return best, bl


def tour_len(P, tour):  # P (n,2), tour (n,) -> closed length
    q = P[tour]; return np.linalg.norm(q - np.roll(q, -1, 0), axis=1).sum()


def make_batch(task, n, B, rng, dtype=np.float32):
    """returns X (B,n+1,3), tgt (B,T) ids, tmask (B,T), pts (B,n,2) for scoring"""
    pts = rng.random((B, n, 2)); X = np.zeros((B, n + 1, 3)); X[:, 0, 2] = 1
    if task == "sort": pts[:, :, 1] = 0
    X[:, 1:, :2] = pts
    if task == "hull": seqs = [[i + 1 for i in hull_ccw(pts[b])] + [0] for b in range(B)]
    elif task == "sort": seqs = [[i + 1 for i in np.argsort(pts[b, :, 0])] + [0] for b in range(B)]
    else: tours, _ = tsp_exact(pts); seqs = [[i + 1 for i in tours[b]] + [0] for b in range(B)]
    T = max(len(s) for s in seqs); tgt = np.zeros((B, T), int); tm = np.zeros((B, T))
    for b, s in enumerate(seqs): tgt[b, :len(s)] = s; tm[b, :len(s)] = 1
    return X.astype(dtype), tgt, tm.astype(dtype), pts


def score(task, pred, tgt, tm, pts):
    """pred (B,maxT) greedy ids. exact = whole sequence equal; tok = fraction of target positions right; valid = a valid answer
    (hull: distinct ids in 1..n; sort/tsp: a permutation of 1..n); ratio = tour length / optimal for valid tsp tours"""
    B, T = tgt.shape; n = pts.shape[1]; pr = np.zeros_like(tgt); m = min(T, pred.shape[1]); pr[:, :m] = pred[:, :m]
    tok = ((pr == tgt) * tm).sum() / tm.sum(); exact = np.mean([(pred[b, :T] == tgt[b, :T]).all() and (pred.shape[1] <= T or pred[b, T:].max() == 0) for b in range(B)])
    valid, ratio = [], []
    for b in range(B):
        s = [int(x) for x in pred[b] if x != 0]; ok = len(s) == len(set(s)) and all(1 <= x <= n for x in s)
        if task != "hull": ok = ok and sorted(s) == list(range(1, n + 1))
        valid.append(ok)
        if task == "tsp" and ok:
            tg = [int(x) - 1 for x in tgt[b] if x]; ratio.append(tour_len(pts[b], np.array([x - 1 for x in s])) / tour_len(pts[b], np.array(tg)))
    return dict(exact=float(exact), tok=float(tok), valid=float(np.mean(valid)), ratio=float(np.mean(ratio)) if ratio else float("nan"))
