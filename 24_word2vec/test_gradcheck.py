"""
Numerical gradient check for the hand-written Word2Vec backward, in float64.

Pass criterion (house rule from 10_unet entry 5): MEDIAN relative error over
the checked entries is below MEDIAN_TOL; the worst entry is printed and
plotted but not gated.

Checked, on real text8 ids (first 40k tokens, vocab capped to the ids that
occur) with random embeddings, for all four variants:
  skip-gram + negative sampling, CBOW + negative sampling,
  skip-gram + hierarchical softmax, CBOW + hierarchical softmax.
Both Win and Wout are checked. Entries sampled per tensor are chosen from the
rows that the batch actually touches (all other rows have exactly zero
gradient, which would make the median trivially 0 and the check vacuous);
a separate check asserts untouched rows have exactly zero gradient.

Figure: figures/gradcheck_summary.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data as D
import w2v

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
EPS, MEDIAN_TOL, N_SAMPLES = 1e-6, 1e-6, 40
C_OK, C_BAD = "#2E7D32", "#C62828"


def rel_err(a, b):
    return abs(a - b) / max(1e-12, abs(a) + abs(b))


def make_batch(model, spec, ids, rng, B=64, C=3):
    if model == "sg":
        c, t = D.skipgram_pairs(ids, C, rng)
        c, t = c[:B], t[:B]
        in_idx, in_mask = c[:, None], np.ones((B, 1))
    else:
        ctx, m, t = D.cbow_examples(ids, C, rng)
        in_idx, in_mask, t = ctx[:B], m[:B], t[:B]
    out_idx, lab, om = spec(t)
    return in_idx, in_mask, out_idx, lab, om


def run():
    rng = np.random.default_rng(0)
    ids_all, counts, words, w2i = D.load_corpus()
    ids = ids_all[:40000]
    uniq, inv = np.unique(ids, return_inverse=True)          # compact vocab of ids that occur
    ids = inv.astype(np.int64)
    cnt = np.bincount(ids)
    V, dim = len(uniq), 12
    print(f"real text8 slice: 40000 tokens, {V} distinct words, dim {dim}")
    results = []
    for model in ("sg", "cbow"):
        for kind in ("ns", "hs"):
            spec = w2v.OutputSpec(kind, V, cnt, neg=5, rng=rng, table_size=100000)
            Win = rng.normal(0, 0.3, (V, dim))
            Wout = rng.normal(0, 0.3, (spec.n_out, dim))
            batch = make_batch(model, spec, ids, rng)

            def loss():
                return w2v.loss_and_grads(Win, Wout, *batch)[0]

            _, gin, gout, _ = w2v.loss_and_grads(Win, Wout, *batch)
            gW, gWo = w2v.dense_grads(Win, Wout, gin, gout)
            untouched_ok = (np.abs(gW[np.setdiff1d(np.arange(V), batch[0])]).max(initial=0) == 0 and
                            np.abs(gWo[np.setdiff1d(np.arange(spec.n_out), batch[2])]).max(initial=0) == 0)
            for pname, P, G, rows in (("Win", Win, gW, np.unique(batch[0])),
                                      ("Wout", Wout, gWo, np.unique(batch[2][batch[4] > 0]))):
                pick = rng.choice(rows, size=min(N_SAMPLES, len(rows)), replace=False)
                errs = []
                for r in pick:
                    k = rng.integers(dim)
                    orig = P[r, k]
                    P[r, k] = orig + EPS; lp = loss()
                    P[r, k] = orig - EPS; lm = loss()
                    P[r, k] = orig
                    errs.append(rel_err((lp - lm) / (2 * EPS), G[r, k]))
                errs = np.array(errs)
                med, worst = float(np.median(errs)), float(errs.max())
                ok = med < MEDIAN_TOL and untouched_ok
                name = f"{model}-{kind} {pname}"
                results.append((name, med, worst, ok))
                print(f"  {name:<16} median {med:.3e}  worst {worst:.3e}  "
                      f"untouched-rows-zero {untouched_ok}  {'PASS' if ok else 'FAIL   <--'}")
    return results


def plot(results):
    os.makedirs(FIGDIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(results))
    med = [max(r[1], 1e-16) for r in results]
    worst = [max(r[2], 1e-16) for r in results]
    ax.bar(x - 0.2, med, 0.4, color=[C_OK if r[3] else C_BAD for r in results], label="median")
    ax.bar(x + 0.2, worst, 0.4, color="#9E9E9E", label="worst")
    ax.axhline(MEDIAN_TOL, ls="--", color="k", lw=1, label=f"gate {MEDIAN_TOL:g}")
    ax.set_yscale("log"); ax.set_ylabel("relative error")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in results], rotation=40, ha="right")
    ax.set_title("word2vec gradcheck (float64, real text8 batch)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "gradcheck_summary.png"), dpi=140)


if __name__ == "__main__":
    res = run()
    plot(res)
    print("ALL PASS" if all(r[3] for r in res) else "SOME FAILED")
    raise SystemExit(0 if all(r[3] for r in res) else 1)
