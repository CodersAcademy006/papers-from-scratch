"""text8 loading, vocabulary, subsampling and (center, context) pair generation."""
import os
import zipfile
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("W2V_DATA", os.path.join(HERE, "data"))


def load_text8(path=None):
    path = path or os.path.join(DATA, "text8.zip")
    with zipfile.ZipFile(path) as z:
        return z.read("text8").decode().split()


def build_vocab(tokens, min_count=5):
    """Words sorted by descending count (so id order == frequency rank)."""
    items = [(w, c) for w, c in Counter(tokens).items() if c >= min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    words = [w for w, _ in items]
    cnt = np.array([c for _, c in items], dtype=np.int64)
    return words, cnt, {w: i for i, w in enumerate(words)}


def encode(tokens, w2i):
    return np.array([w2i[t] for t in tokens if t in w2i], dtype=np.int64)


def load_corpus(min_count=5):
    """(ids, counts, words, w2i) for text8; cached because tokenising 17M words takes ~30 s."""
    cache = os.path.join(DATA, f"corpus_mc{min_count}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        words = str(z["words"]).split("\n")
        return z["ids"], z["counts"], words, {w: i for i, w in enumerate(words)}
    tok = load_text8()
    words, cnt, w2i = build_vocab(tok, min_count)
    ids = encode(tok, w2i)
    np.savez(cache, ids=ids, counts=cnt, words=np.array("\n".join(words)))
    return ids, cnt, words, w2i


def keep_prob(counts, t):
    """1310.4546 eq. 5 discards w with P = 1 - sqrt(t/f); keep prob = sqrt(t/f)."""
    f = counts / counts.sum()
    return np.minimum(1.0, np.sqrt(t / f))


def subsample(ids, kp, rng):
    return ids[rng.random(len(ids)) < kp[ids]]


def skipgram_pairs(ids, C, rng):
    """Dynamic window (1301.3781 sec 3.2): each position draws R~U{1..C}, predicts
    the R words on each side. Returns shuffled (center, context)."""
    n = len(ids)
    R = rng.integers(1, C + 1, n)
    cs, ts = [], []
    for d in range(1, min(C, n - 1) + 1):
        i = np.nonzero(R[:n - d] >= d)[0]          # i -> i+d
        cs.append(ids[i]); ts.append(ids[i + d])
        j = np.nonzero(R[d:] >= d)[0] + d          # j -> j-d
        cs.append(ids[j]); ts.append(ids[j - d])
    c, t = np.concatenate(cs), np.concatenate(ts)
    p = rng.permutation(len(c))
    return c[p], t[p]


def cbow_examples(ids, C, rng):
    """CBOW: target = word i, input = words within R~U{1..C} on both sides.
    Returns shuffled (ctx (N,2C), mask (N,2C), target (N,))."""
    n = len(ids)
    R = rng.integers(1, C + 1, n)
    offs = np.concatenate([np.arange(-C, 0), np.arange(1, C + 1)])
    pos = np.arange(n)[:, None] + offs[None, :]
    mask = (np.abs(offs)[None, :] <= R[:, None]) & (pos >= 0) & (pos < n)
    ctx = ids[np.clip(pos, 0, n - 1)]
    p = rng.permutation(n)
    return ctx[p], mask[p].astype(np.float64), ids[p]
