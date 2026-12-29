"""Embedded Reber ablation on the numba kernel. Variants isolate why Experiment 1 stalls. --smoke runs all code paths.
`paper` is the paper's rule with training strings drawn as Sec 5.1.3 says (duplicates allowed); `dedup` is our old data."""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from lstm import LSTM
from fast import run_seq
from reber import embedded, make_set, valid_next, SYM

KEYS = ("Wc", "Win", "Wout", "bin", "bout", "Wo")
VARIANTS = {  # name: (dedup training strings, online, cross-entropy)
    "paper": (False, True, False),
    "dedup": (True, True, False),
    "seq_update": (False, False, False),
    "cross_entropy": (False, True, True),
}
OUT = "results_fast.json"


def make_data(set_seed, dedup):
    rng = np.random.default_rng(1000 + set_seed)
    tr = make_set(256, rng) if dedup else [embedded(rng) for _ in range(256)]
    seen = {"".join(s) for s in tr}
    te = []
    while len(te) < 256:
        s = embedded(rng)
        if "".join(s) not in seen:
            te.append(s)
    def prep(strs):
        out = []
        for s in strs:
            ids = np.array([SYM.index(c) for c in s])
            valid = [np.array([c in valid_next(s[:t + 1]) for c in SYM]) for t in range(len(s) - 1)]
            out.append((ids[:-1], ids[1:], len(s) - 1, np.array(valid), s))
        return out
    return prep(tr), prep(te)


def evaluate(W, data, size, contexts):
    ok_seq = ok_sym = n = 0
    for X, T, L, valid, s in data:
        Y = run_seq(*W, X, T, L, size, 0.0, False, True, False)
        ok = np.array([Y[t][valid[t]].min() > Y[t][~valid[t]].max() for t in range(L)])
        ok_seq += ok.all(); ok_sym += ok.sum(); n += L
        for t in range(L):
            key = s[t] + ">" + "".join(c for c, v in zip(SYM, valid[t]) if v)
            c = contexts.setdefault(key, [0, 0]); c[0] += int(ok[t]); c[1] += 1
    return float(ok_seq / len(data)), float(ok_sym / n)


def trial(job):
    variant, blocks, size, lr, seed, max_seq, deadline = job
    if time.time() >= deadline:
        return None
    dedup, online, ce = VARIANTS[variant]
    tr, te = make_data(seed % 3, dedup)  # Sec 5.1.5: three set pairs, several weight inits each
    net = LSTM(7, 7, blocks, size, lambda b: -(b + 1), seed=seed)
    W = [net.p[k] for k in KEYS]
    order = np.random.default_rng(seed)
    seen, solved, curve, t0, row = 0, None, [], time.time(), {}
    while seen < max_seq and time.time() < deadline and solved is None:
        loss = 0.0
        for i in order.integers(256, size=1000):
            X, T, L, _, _ = tr[i]
            Y = run_seq(*W, X, T, L, size, lr, True, online, ce)
            loss += 0.5 * float(((Y - np.eye(7)[T]) ** 2).sum())
        seen += 1000
        ctx = {}
        tr_seq, tr_sym = evaluate(W, tr, size, {})
        te_seq, te_sym = evaluate(W, te, size, ctx)
        row = dict(seqs=seen, loss=loss / 1000, train_seq_acc=tr_seq, test_seq_acc=te_seq, train_sym_acc=tr_sym,
                   test_sym_acc=te_sym, worst_ctx_acc=min(a / b for a, b in ctx.values()),
                   seqs_per_sec=seen / (time.time() - t0), elapsed_s=time.time() - t0,
                   in_gate_bias_mean=float(W[3].mean()), out_gate_bias_mean=float(W[4].mean()),
                   **{f"wnorm_{k}": float(np.linalg.norm(v)) for k, v in zip(KEYS, W)},
                   **{f"ctx_{k}": a / b for k, (a, b) in ctx.items()})
        if seen % (25000 if max_seq > 200000 else 5000) == 0 or (tr_seq == 1 and te_seq == 1):
            curve.append(row)
        if tr_seq == 1.0 and te_seq == 1.0:
            solved = seen
    return dict(variant=variant, arch=f"{blocks}-{size}", lr=lr, seed=seed, solved_at=solved, seen=seen, final=row,
                curve=curve)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    long = "--long" in sys.argv  # paper rule only, 1M sequences
    if long:
        for k in list(VARIANTS):
            if k != "paper":
                del VARIANTS[k]
        OUT = "results_long.json"
    minutes = float(sys.argv[sys.argv.index("--deadline") + 1]) if "--deadline" in sys.argv else 300
    deadline = time.time() + minutes * 60
    configs = [(4, 1, .1), (3, 2, .5)] if smoke else [(4, 1, .1), (4, 1, .5), (3, 2, .1), (3, 2, .2), (3, 2, .5)]
    jobs = [(v, b, s, lr, seed, 2000 if smoke else (1000000 if long else 150000), deadline)
            for seed in range(1 if smoke else 30) for v in VARIANTS for b, s, lr in configs]
    results = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(trial, jobs):
            if r is None:
                continue
            results.append(r)
            print(len(results), "/", len(jobs), r["variant"], r["arch"], r["lr"], r["seed"], "solved_at", r["solved_at"],
                  "test_sym", round(r["final"]["test_sym_acc"], 3), flush=True)
            json.dump(results, open("smoke_" + OUT if smoke else OUT, "w"))
    for v in VARIANTS:
        rs = [r for r in results if r["variant"] == v]
        print("SUMMARY", v, sum(r["solved_at"] is not None for r in rs), "/", len(rs))
