"""Analogy test (Google Semantic-Syntactic set, 1301.3781 sec 4) and WordSim353 Spearman."""
import os

import numpy as np

from data import DATA


def load_questions(w2i, path=None):
    """Returns ids (Q,4) of in-vocab questions, section index (Q,), section names,
    and total question count per section (including out-of-vocab ones)."""
    path = path or os.path.join(DATA, "questions-words.txt")
    secs, tot, rows, sec_of = [], [], [], []
    for line in open(path):
        if line.startswith(":"):
            secs.append(line[1:].strip()); tot.append(0); continue
        w = line.lower().split()
        tot[-1] += 1
        if all(x in w2i for x in w):
            rows.append([w2i[x] for x in w]); sec_of.append(len(secs) - 1)
    return np.array(rows), np.array(sec_of), secs, np.array(tot)


def normalize(E):
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def analogy(E, q, sec_of, n_sec, restrict=None, chunk=1000):
    """3CosAdd: argmax_x cos(x, b - a + c) with the three question words excluded.
    Candidates = top `restrict` frequent words (ids are frequency ranked) or all.
    Questions with a word outside the candidate set are not covered.
    Returns correct[n_sec], covered[n_sec]."""
    En = normalize(E.astype(np.float32))
    V = len(En) if restrict is None else min(restrict, len(En))
    ok = (q < V).all(1)
    q, so = q[ok], sec_of[ok]
    pred = np.empty(len(q), np.int64)
    C = En[:V]
    for s in range(0, len(q), chunk):
        b = q[s:s + chunk]
        x = En[b[:, 1]] - En[b[:, 0]] + En[b[:, 2]]
        sc = x @ C.T
        r = np.arange(len(b))
        for k in range(3):
            sc[r, b[:, k]] = -np.inf
        pred[s:s + chunk] = sc.argmax(1)
    hit = pred == q[:, 3]
    correct = np.bincount(so, weights=hit, minlength=n_sec)
    covered = np.bincount(so, minlength=n_sec)
    return correct, covered


def summarize(correct, covered, total, secs):
    """Semantic = first 5 sections, syntactic = remaining 9 (the paper's split)."""
    out = {}
    for name, sl in (("sem", slice(0, 5)), ("syn", slice(5, None)), ("all", slice(None))):
        c, v, t = correct[sl].sum(), covered[sl].sum(), total[sl].sum()
        out[name] = dict(acc_covered=float(c / max(v, 1)), acc_all=float(c / t),
                         covered=int(v), total=int(t))
    out["per_section"] = {s: float(correct[i] / max(covered[i], 1)) for i, s in enumerate(secs)}
    return out


def _rank(x):
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):           # average ranks over ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def wordsim(E, w2i, path=None):
    path = path or os.path.join(DATA, "wordsim353.tsv")
    En = normalize(E.astype(np.float32))
    a, b, h = [], [], []
    for line in open(path):
        if line.startswith("#"):
            continue
        w1, w2, s = line.split("\t")
        w1, w2 = w1.lower(), w2.lower()
        if w1 in w2i and w2 in w2i:
            a.append(w2i[w1]); b.append(w2i[w2]); h.append(float(s))
    cos = (En[a] * En[b]).sum(1)
    rho = float(np.corrcoef(_rank(cos), _rank(np.array(h)))[0, 1])
    return rho, len(a)


def neighbors(E, words, w2i, i2w, k=8):
    En = normalize(E.astype(np.float32))
    out = {}
    for w in words:
        if w not in w2i:
            continue
        sc = En @ En[w2i[w]]
        out[w] = [i2w[j] for j in np.argsort(-sc)[1:k + 1]]
    return out
