"""Experiment 1 (embedded Reber grammar), Section 5.1: 256 train / 256 disjoint test strings, ONLINE learning (one weight
update per time step, truncated RTRL, lstm.rtrl), success = every symbol of every train AND test sequence predicted
correctly (the |valid| most active outputs == valid set). Trials run in a process pool."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lstm import LSTM, rtrl
from reber import make_set, onehot, valid_next, SYM

MAX_SEQ, EVAL_EVERY, DEADLINE_MIN = 150000, 1000, 120
WORKERS = 4
t_start = time.time()
if "--deadline" in sys.argv: DEADLINE_MIN = float(sys.argv[sys.argv.index("--deadline") + 1])
import wandb


def prep(strs):
    return [(onehot(s[:-1]), onehot(s[1:]), s) for s in strs]


def accuracy(net, data, ctx=None):
    """Paper criterion (Sec 5.1.3): the |valid| most active outputs equal the valid set. ctx (dict) collects per-context
    hits keyed by (current symbol, sorted valid set), so a plateau can be traced to one grammar context."""
    ok_seq, ok_sym, n_sym = 0, 0, 0
    for X, _, s in data:
        Y = net.forward(X, keep=False)
        good = True
        for t in range(len(Y)):
            v = valid_next(s[:t + 1])
            top = {SYM[i] for i in np.argsort(-Y[t])[:len(v)]}
            ok = top == v
            ok_sym += ok; n_sym += 1; good &= ok
            if ctx is not None:
                h = ctx.setdefault((s[t], "".join(sorted(v))), [0, 0]); h[0] += ok; h[1] += 1
        ok_seq += good
    return ok_seq / len(data), ok_sym / n_sym


def trial(a):
    arch, lr, seed, set_seed, max_seq, deadline = a
    rng = np.random.default_rng(1000 + set_seed)
    tr = make_set(256, rng); te = make_set(256, rng, exclude=["".join(s) for s in tr])
    trd, ted = prep(tr), prep(te)
    blocks, size = arch
    net = LSTM(7, 7, blocks, size, lambda b: -(b + 1), seed=seed)
    if time.time() >= deadline: return None   # deadline hit before this trial started
    t0 = time.time()
    run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="14_lstm",
                     name=f"lstm-{blocks}x{size}-lr{lr}-s{seed}-set{set_seed}", reinit=True, mode=os.environ.get("WANDB_MODE", "offline"),
                     config=dict(blocks=blocks, size=size, lr=lr, seed=seed, set_seed=set_seed, weights=net.n_weights()))
    order = np.random.default_rng(seed)
    seen, hist, solved = 0, [], None
    while seen < max_seq and time.time() < deadline:
        gn = 0; Lsum = 0
        for _ in range(EVAL_EVERY):
            X, T_, _ = trd[order.integers(256)]
            L, _, g = rtrl(net, X, T_, lr)   # online: weights change inside, every time step
            gn += g; Lsum += L; seen += 1
        sabs = float(np.mean([np.abs((net.forward(trd[i][0]), net.cache[-1][4])[1]).mean() for i in range(16)]))
        ctx = {}; tra, trs = accuracy(net, trd); tea, tes = accuracy(net, ted, ctx)
        h = lambda k: ctx[k][0] / ctx[k][1] if k in ctx else 1.0
        row = dict(seqs=seen, loss=Lsum / EVAL_EVERY, grad_norm=gn / EVAL_EVERY, train_seq_acc=tra, test_seq_acc=tea,
                   train_sym_acc=trs, test_sym_acc=tes, **{f"wnorm_{k}": float(np.linalg.norm(v)) for k, v in net.p.items()},
                   out_gate_bias_mean=float(net.p["bout"].mean()), in_gate_bias_mean=float(net.p["bin"].mean()),
                   cell_state_abs_mean=sabs, acc_ctx_tp=h(('B', 'PT')), acc_ctx_x_then_sx=h(('X', 'SX')), acc_ctx_x_then_tv=h(('X', 'TV')),
                   acc_ctx_worst=min(h(k) for k in ctx), seqs_per_sec=seen / (time.time() - t0), elapsed_s=time.time() - t0, lr=lr)
        wandb.log(row, step=seen); hist.append(row)
        if tra == 1.0 and tea == 1.0:
            solved = seen; break
    wandb.summary["solved_at"] = solved if solved else -1
    wandb.finish()
    return dict(arch=f"{blocks}-{size}", weights=net.n_weights(), lr=lr, seed=seed, set_seed=set_seed, solved_at=solved,
                worst_ctx={f'{k[0]}>{k[1]}': v[0] / v[1] for k, v in ctx.items() if v[0] < v[1]},
                final_test_sym=hist[-1]["test_sym_acc"], seen=seen, curve=[(h["seqs"], h["test_sym_acc"]) for h in hist],
                n_metric_keys=len(hist[-1]))


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    max_seq = int(os.environ.get("PFS_MAX_SEQ", 3000 if smoke else MAX_SEQ))
    deadline = t_start + DEADLINE_MIN * 60
    jobs = [((blocks, size), lr, seed, seed, max_seq, deadline) for (blocks, size) in ((4, 1), (3, 2))
            for lr in ((0.5,) if smoke else (0.1, 0.2, 0.5)) for seed in range(1 if smoke else 5)]
    results = []
    with Pool(2 if smoke else WORKERS) as pool:
        for r in pool.imap(trial, jobs):
            if r is None: continue
            results.append(r); print(json.dumps({k: v for k, v in r.items() if k != "curve"}), flush=True)
            json.dump(results, open("logs/results_smoke.json" if smoke else "logs/results.json", "w"), indent=1)
    curves = {f"{r['arch']} lr{r['lr']} s{r['seed']}": r["curve"] for r in results}
    if smoke: sys.exit()
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, v in curves.items():
        a = np.array(v); ax.plot(a[:, 0], a[:, 1], lw=1, label=k)
    ax.set_xlabel("training sequences presented"); ax.set_ylabel("test symbol accuracy"); ax.set_title("14 LSTM, embedded Reber grammar")
    ax.legend(fontsize=6, ncol=3); plt.tight_layout(); plt.savefig("figures/learning_curves.png", dpi=130)
    labels = [f"{r['arch']} lr{r['lr']} s{r['seed']}" for r in results]
    vals = [r["solved_at"] or max_seq for r in results]
    fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(range(len(vals)), vals, color=["#2a7f62" if r["solved_at"] else "#b3402a" for r in results])
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=75, fontsize=6); ax.set_ylabel("sequences until all correct (red = never)")
    plt.tight_layout(); plt.savefig("figures/sequences_to_solve.png", dpi=130)
