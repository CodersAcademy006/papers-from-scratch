"""
Word2Vec core in numpy: one sigmoid-output kernel that covers all four
variants of the two papers.

    input side :  h = mean of Win[in_idx]            skip-gram: 1 word, CBOW: <=2C words
    output side:  M "output units" per example, each with a vector Wout[j],
                  a label y in {0,1} and a mask
    score      :  s_m = h . Wout[out_idx_m]
    loss       :  sum_m mask_m * BCE(sigma(s_m), y_m)

  negative sampling (1310.4546 eq. 4): outputs = [target] + K noise words, y = [1,0,..,0]
  hierarchical softmax (1301.3781 sec 2.1, Huffman tree): outputs = inner nodes on the
  path root -> target, y_j = 1 - code_j (the convention of the released C code),
  mask = path length.

Backward is written by hand: dL/ds = mask*(sigma(s)-y), dh = sum_m ds_m Wout_m,
dWout_m = ds_m h, dWin_i = dh * mask_i / count. Gradients are returned sparse
(row indices + rows) so a training step touches only the rows used.
"""
import heapq

import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))   # no overflow warnings for large |x|


def bce_with_logits(s, y):
    return np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))


def loss_and_grads(Win, Wout, in_idx, in_mask, out_idx, labels, out_mask):
    """in_idx/in_mask (B,Cn); out_idx/labels/out_mask (B,M). Returns
    loss (sum over batch), (gin_idx, gin_rows), (gout_idx, gout_rows), stats."""
    dt = Win.dtype
    cnt = np.maximum(in_mask.sum(1, keepdims=True), 1.0)             # (B,1)
    wi = (in_mask / cnt).astype(dt)                                  # (B,Cn)
    h = np.einsum("bc,bcd->bd", wi, Win[in_idx])                     # (B,D)
    Wo = Wout[out_idx]                                               # (B,M,D)
    s = np.einsum("bd,bmd->bm", h, Wo)                               # (B,M)
    labels = labels.astype(dt)
    out_mask = out_mask.astype(dt)
    loss = float((bce_with_logits(s, labels) * out_mask).sum(dtype=np.float64))
    p = sigmoid(s)
    ds = (p - labels) * out_mask                                     # (B,M)
    dh = np.einsum("bm,bmd->bd", ds, Wo)                             # (B,D)
    gout_rows = ds[:, :, None] * h[:, None, :]                       # (B,M,D)
    gin_rows = wi[:, :, None] * dh[:, None, :]                       # (B,Cn,D)
    pos = (labels > 0.5) & (out_mask > 0)
    neg = (labels < 0.5) & (out_mask > 0)
    stats = dict(p_pos=float(p[pos].mean()) if pos.any() else 0.0,
                 p_neg=float(p[neg].mean()) if neg.any() else 0.0,
                 s_abs=float(np.abs(s[out_mask > 0]).mean()),
                 n_units=float(out_mask.sum()))
    return loss, (in_idx, gin_rows), (out_idx, gout_rows), stats


def sgd_step(Win, Wout, gin, gout, lr):
    # np.add.at sums duplicate rows (a frequent word appears many times per batch)
    np.add.at(Win, gin[0], -lr * gin[1])
    np.add.at(Wout, gout[0], -lr * gout[1])


def dense_grads(Win, Wout, gin, gout):
    gW, gWo = np.zeros_like(Win), np.zeros_like(Wout)
    np.add.at(gW, gin[0], gin[1])
    np.add.at(gWo, gout[0], gout[1])
    return gW, gWo


def build_huffman(counts):
    """Huffman tree over words. Returns points (V,L) inner-node ids on the path,
    codes (V,L) bits, lens (V,). Inner nodes are numbered 0..V-2 (root = V-2)."""
    V = len(counts)
    heap = [(int(c), i) for i, c in enumerate(counts)]          # leaves 0..V-1
    heapq.heapify(heap)
    parent, bit = {}, {}
    nxt = V
    while len(heap) > 1:
        c1, n1 = heapq.heappop(heap)
        c2, n2 = heapq.heappop(heap)
        parent[n1], bit[n1] = nxt, 0
        parent[n2], bit[n2] = nxt, 1
        heapq.heappush(heap, (c1 + c2, nxt))
        nxt += 1
    root = nxt - 1
    paths, codes = [], []
    for w in range(V):
        pts, cds, n = [], [], w
        while n != root:
            cds.append(bit[n]); n = parent[n]; pts.append(n - V)
        paths.append(pts[::-1]); codes.append(cds[::-1])
    L = max(len(p) for p in paths)
    P = np.zeros((V, L), np.int64); Cd = np.zeros((V, L), np.float64)
    lens = np.array([len(p) for p in paths])
    for w in range(V):
        P[w, :lens[w]] = paths[w]; Cd[w, :lens[w]] = codes[w]
    return P, Cd, lens


class OutputSpec:
    """Builds (out_idx, labels, out_mask) for a batch of target ids."""

    def __init__(self, kind, V, counts, neg=5, rng=None, power=0.75, table_size=10_000_000):
        self.kind, self.neg, self.rng = kind, neg, rng
        if kind == "ns":
            pr = counts.astype(np.float64) ** power
            pr /= pr.sum()
            # unigram^0.75 table, 1310.4546 sec 2.2; sampling is one gather
            self.table = np.repeat(np.arange(V, dtype=np.int64),
                                   np.round(pr * table_size).astype(np.int64))
            self.n_out = V
        else:
            self.P, self.C, self.lens = build_huffman(counts)
            self.n_out = V - 1

    def __call__(self, target):
        B = len(target)
        if self.kind == "ns":
            noise = self.table[self.rng.integers(0, len(self.table), (B, self.neg))]
            out = np.concatenate([target[:, None], noise], 1)
            lab = np.zeros(out.shape); lab[:, 0] = 1.0
            mask = np.ones(out.shape); mask[:, 1:] = (noise != target[:, None])  # skip noise == target
            return out, lab, mask
        L = self.P.shape[1]
        out = self.P[target]
        lab = 1.0 - self.C[target]
        mask = (np.arange(L)[None, :] < self.lens[target][:, None]).astype(np.float64)
        return out, lab, mask
