"""Experiment 1 (embedded Reber grammar), Section 5.1: 256 train / 256 disjoint test strings, per-sequence SGD,
success = every symbol of every train AND test sequence predicted correctly (top-|valid| outputs == valid set)."""
import json, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lstm import LSTM
from reber import make_set, onehot, valid_next, SYM

MAX_SEQ, EVAL_EVERY, DEADLINE_MIN = 60000, 512, 120
t_start = time.time()
import wandb


def prep(strs):
    return [(onehot(s[:-1]), onehot(s[1:]), s) for s in strs]


def accuracy(net, data):
    ok_seq, ok_sym, n_sym = 0, 0, 0
    for X, _, s in data:
        Y = net.forward(X, keep=False)
        good = True
        for t in range(len(Y)):
            v = valid_next(s[:t + 1])
            top = {SYM[i] for i in np.argsort(-Y[t])[:len(v)]}
            ok = top == v
            ok_sym += ok; n_sym += 1; good &= ok
        ok_seq += good
    return ok_seq / len(data), ok_sym / n_sym


def trial(arch, lr, seed, set_seed, curves):
    rng = np.random.default_rng(1000 + set_seed)
    tr = make_set(256, rng); te = make_set(256, rng, exclude=["".join(s) for s in tr])
    trd, ted = prep(tr), prep(te)
    blocks, size = arch
    net = LSTM(7, 7, blocks, size, lambda b: -(b + 1), seed=seed)
    run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="14_lstm",
                     name=f"lstm-{blocks}x{size}-lr{lr}-s{seed}-set{set_seed}", reinit=True,
                     config=dict(blocks=blocks, size=size, lr=lr, seed=seed, set_seed=set_seed, weights=net.n_weights()))
    order = np.random.default_rng(seed)
    seen, hist, solved = 0, [], None
    while seen < MAX_SEQ and (time.time() - t_start) / 60 < DEADLINE_MIN:
        gn = 0; Lsum = 0
        for _ in range(EVAL_EVERY):
            X, T_, _ = trd[order.integers(256)]
            L, G, _ = net.loss_grads(X, T_)
            for k in net.p: net.p[k] -= lr * G[k]
            gn += np.sqrt(sum((g ** 2).sum() for g in G.values())); Lsum += L; seen += 1
        tra, trs = accuracy(net, trd); tea, tes = accuracy(net, ted)
        row = dict(seqs=seen, loss=Lsum / EVAL_EVERY, grad_norm=gn / EVAL_EVERY, train_seq_acc=tra, test_seq_acc=tea,
                   train_sym_acc=trs, test_sym_acc=tes, **{f"wnorm_{k}": float(np.linalg.norm(v)) for k, v in net.p.items()},
                   out_gate_bias_mean=float(net.p["bout"].mean()), in_gate_bias_mean=float(net.p["bin"].mean()))
        wandb.log(row, step=seen); hist.append(row)
        if tra == 1.0 and tea == 1.0:
            solved = seen; break
    wandb.summary["solved_at"] = solved if solved else -1
    wandb.finish()
    curves[f"{blocks}x{size} lr{lr} s{seed}"] = [(h["seqs"], h["test_sym_acc"]) for h in hist]
    return dict(arch=f"{blocks}-{size}", weights=net.n_weights(), lr=lr, seed=seed, set_seed=set_seed, solved_at=solved,
                final_test_sym=hist[-1]["test_sym_acc"], seen=seen)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if smoke: MAX_SEQ = 1024
    results, curves = [], {}
    for arch in ((4, 1), (3, 2)):
        for lr in ((0.1,) if smoke else (0.1, 0.2, 0.5)):
            for seed in range(1 if smoke else 3):
                r = trial(arch, lr, seed, seed, curves); results.append(r); print(json.dumps(r), flush=True)
                json.dump(results, open("logs/results_smoke.json" if smoke else "logs/results.json", "w"), indent=1)
    if smoke: sys.exit()
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, v in curves.items():
        a = np.array(v); ax.plot(a[:, 0], a[:, 1], lw=1, label=k)
    ax.set_xlabel("training sequences presented"); ax.set_ylabel("test symbol accuracy"); ax.set_title("14 LSTM, embedded Reber grammar")
    ax.legend(fontsize=6, ncol=3); plt.tight_layout(); plt.savefig("figures/learning_curves.png", dpi=130)
    labels = [f"{r['arch']} lr{r['lr']} s{r['seed']}" for r in results]
    vals = [r["solved_at"] or MAX_SEQ for r in results]
    fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(range(len(vals)), vals, color=["#2a7f62" if r["solved_at"] else "#b3402a" for r in results])
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=75, fontsize=6); ax.set_ylabel("sequences until all correct (red = never)")
    plt.tight_layout(); plt.savefig("figures/sequences_to_solve.png", dpi=130)
