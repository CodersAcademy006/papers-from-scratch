"""The three algorithmic tasks of the NTM paper (Sec. 4), generated from the paper's own specification (no dataset exists).
Every generator returns X (steps,B,Dx), Y (steps,B,Dy), mask (steps,B); the loss/metrics only count masked (output-phase) steps.
Within one batch every sequence has the same length parameters, so there is no padding."""
import numpy as np


def copy_batch(rng, B, T, bits=8):
    """T random bit vectors, a delimiter step, then the net must emit the T vectors with zero input. Dx=bits+1, Dy=bits."""
    d = rng.integers(0, 2, (T, B, bits)).astype(float)
    X = np.zeros((2 * T + 1, B, bits + 1)); Y = np.zeros((2 * T + 1, B, bits)); m = np.zeros((2 * T + 1, B))
    X[:T, :, :bits] = d; X[T, :, bits] = 1
    Y[T + 1:] = d; m[T + 1:] = 1
    return X, Y, m


def repeat_copy_batch(rng, B, T, R, bits=8):
    """T vectors + a delimiter step carrying the repeat count R (scaled R/10, ponytail: paper normalises to mean 0 / var 1),
    output R copies followed by an end-marker step (extra output channel). Dx=bits+2, Dy=bits+1."""
    d = rng.integers(0, 2, (T, B, bits)).astype(float)
    n = T + 1 + R * T + 1
    X = np.zeros((n, B, bits + 2)); Y = np.zeros((n, B, bits + 1)); m = np.zeros((n, B))
    X[:T, :, :bits] = d; X[T, :, bits] = 1; X[T, :, bits + 1] = R / 10.0
    Y[T + 1:T + 1 + R * T, :, :bits] = np.tile(d, (R, 1, 1)); Y[T + 1 + R * T, :, bits] = 1
    m[T + 1:] = 1
    return X, Y, m


def assoc_batch(rng, B, n_items, bits=6, L=3):
    """n_items items of L vectors of `bits` bits, each preceded by a delimiter; then a query delimiter + one item chosen among the
    first n-1; the net must output the item that followed it. Dx=bits+2 (item delim, query delim), Dy=bits."""
    items = rng.integers(0, 2, (n_items, L, B, bits)).astype(float)
    q = rng.integers(0, n_items - 1, B)
    n = n_items * (L + 1) + (L + 1) + L
    X = np.zeros((n, B, bits + 2)); Y = np.zeros((n, B, bits)); m = np.zeros((n, B))
    t = 0
    for i in range(n_items):
        X[t, :, bits] = 1; t += 1
        X[t:t + L, :, :bits] = items[i]; t += L
    X[t, :, bits + 1] = 1; t += 1
    X[t:t + L, :, :bits] = items[q, :, np.arange(B)].transpose(1, 0, 2); t += L
    Y[t:t + L] = items[q + 1, :, np.arange(B)].transpose(1, 0, 2); m[t:t + L] = 1
    return X, Y, m


TASKS = {"copy": dict(dx=9, dy=8), "repeat": dict(dx=10, dy=9), "assoc": dict(dx=8, dy=6)}


def sample(task, rng, B, size):
    """size = length parameter: copy T; repeat (T,R); assoc n_items."""
    if task == "copy": return copy_batch(rng, B, size)
    if task == "repeat": return repeat_copy_batch(rng, B, *size)
    return assoc_batch(rng, B, size)
