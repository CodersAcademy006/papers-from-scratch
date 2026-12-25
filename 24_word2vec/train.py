"""
Train word2vec on text8 (numpy only). One run = one (model, loss) variant.

  python train.py --name sg_ns --model sg --loss ns --epochs 3
  python train.py --name smoke --max-tokens 400000 --epochs 1 --smoke   # tiny end-to-end pass

Plain SGD, lr 0.025 decayed linearly to ~0 over all epochs (1301.3781 sec 4.3 /
the released C code), minibatches of (center, target) pairs with duplicate rows
summed (np.add.at). Logs live to wandb (offline fallback), a text log in logs/,
curves in figures/.
"""
import argparse
import json
import os
import resource
import signal
import time
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data as D
import evaluate as E
import w2v

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("W2V_OUT", HERE)          # Kaggle: /kaggle/working
LOGDIR, FIGDIR = os.path.join(OUT, "logs"), os.path.join(OUT, "figures")
EMBDIR = os.path.join(OUT, "emb")
PROBE = ["france", "king", "january", "dog", "computer", "run", "good", "paris", "two", "red"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()


@contextmanager
def stage(name, seconds, log):
    """Per-stage timeout via SIGALRM (main thread only)."""
    def boom(*_):
        raise TimeoutError(f"stage '{name}' exceeded {seconds}s")
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(int(seconds))
    t = time.time()
    try:
        yield
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
        log(f"[stage] {name} {time.time() - t:.1f}s")


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if os.uname().sysname == "Darwin" else r / 1e3


def batches(args, ids, kp, rng):
    """Yields (in_idx, in_mask, target, frac_of_chunk_done_at_batch_end, chunk_raw_len)."""
    starts = np.arange(0, len(ids), args.chunk)
    for s in rng.permutation(starts):
        raw = ids[s:s + args.chunk]
        sub = D.subsample(raw, kp, rng)
        if len(sub) < 2 * args.window + 2:
            continue
        if args.model == "sg":
            c, t = D.skipgram_pairs(sub, args.window, rng)
            n = len(c)
            for b in range(0, n, args.batch):
                cc = c[b:b + args.batch]
                yield cc[:, None], np.ones((len(cc), 1)), t[b:b + args.batch], min(1.0, (b + args.batch) / n), len(raw)
        else:
            ctx, m, t = D.cbow_examples(sub, args.window, rng)
            n = len(t)
            keep = m.sum(1) > 0
            ctx, m, t = ctx[keep], m[keep], t[keep]
            n = len(t)
            for b in range(0, n, args.batch):
                yield ctx[b:b + args.batch], m[b:b + args.batch], t[b:b + args.batch], min(1.0, (b + args.batch) / n), len(raw)


def evaluate_all(Win, qs, w2i, restrict):
    q, so, secs, tot = qs
    t = time.time()
    cor, cov = E.analogy(Win, q, so, len(secs), restrict=restrict)
    s = E.summarize(cor, cov, tot, secs)
    rho, nws = E.wordsim(Win, w2i)
    s["wordsim_rho"], s["wordsim_n"], s["eval_s"] = rho, nws, time.time() - t
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=["sg", "cbow"], default="sg")
    ap.add_argument("--loss", choices=["ns", "hs"], default="ns")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.025)
    ap.add_argument("--subsample", type=float, default=1e-4)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=400_000, help="raw tokens per pair-generation chunk")
    ap.add_argument("--max-tokens", type=int, default=0, help="smoke: use only the first N tokens")
    ap.add_argument("--deadline", type=float, default=540.0, help="whole-run seconds; stop training and save")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--restrict", type=int, default=30000, help="analogy candidate vocab (top-N frequent)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb-project", default="papers-from-scratch")
    ap.add_argument("--wandb-entity", default="srjnupadhyay-pune-university")
    ap.add_argument("--wandb-group", default="24_word2vec")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tag run as smoke")
    args = ap.parse_args()

    for d in (LOGDIR, FIGDIR, EMBDIR):
        os.makedirs(d, exist_ok=True)
    log = Tee(os.path.join(LOGDIR, f"{args.name}.log"))
    t0 = time.time()
    log(f"args {vars(args)}")
    rng = np.random.default_rng(args.seed)

    run = None
    if not args.no_wandb:
        try:
            import wandb
            os.environ.setdefault("WANDB_INIT_TIMEOUT", "30")
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                             name=args.name, config=vars(args), tags=["smoke"] if args.smoke else [])
        except Exception as e:                       # offline fallback, said out loud
            log(f"wandb online failed ({type(e).__name__}: {e}); falling back to offline mode")
            import wandb
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                             name=args.name, config=vars(args), mode="offline", tags=["smoke"] if args.smoke else [])
        log(f"wandb mode: {run.settings.mode} url: {getattr(run, 'url', None)}")

    with stage("load corpus", 300, log):
        ids, counts, words, w2i = D.load_corpus(args.min_count)
    if args.max_tokens:
        ids = ids[:args.max_tokens]
    V = len(words)
    kp = D.keep_prob(counts, args.subsample)
    qs = E.load_questions(w2i)
    log(f"tokens {len(ids)}  vocab {V}  analogy questions in vocab {len(qs[0])}/{qs[3].sum()}  "
        f"expected kept after subsampling {kp[ids].mean():.3f}")

    spec = w2v.OutputSpec(args.loss, V, counts, neg=args.neg, rng=rng)
    Win = rng.uniform(-0.5 / args.dim, 0.5 / args.dim, (V, args.dim)).astype(np.float32)
    Wout = np.zeros((spec.n_out, args.dim), np.float32)

    total_raw = len(ids) * args.epochs
    hist = []                                    # (step, tokens, metrics...) for curves
    evals = []
    step, done_raw, n_ex, timed_out = 0, 0, 0, False
    t_train = time.time()
    t_win, ex_win = time.time(), 0
    acc = dict(loss=0.0, units=0.0, p_pos=0.0, p_neg=0.0, s_abs=0.0, gin=0.0, gout=0.0, n=0)
    log("training")
    for ep in range(args.epochs):
        for in_idx, in_mask, target, frac, chunk_len in batches(args, ids, kp, rng):
            # raw tokens consumed so far (progress in the lr schedule, as the C code counts raw words)
            prog = (done_raw + frac * chunk_len) / total_raw
            lr = args.lr * max(1e-4, 1.0 - prog)
            out_idx, lab, om = spec(target)
            loss, gin, gout, st = w2v.loss_and_grads(Win, Wout, in_idx, in_mask, out_idx, lab, om)
            w2v.sgd_step(Win, Wout, gin, gout, lr)
            B = len(target)
            step += 1; n_ex += B; ex_win += B
            if frac >= 1.0:
                done_raw += chunk_len
            acc["loss"] += loss; acc["units"] += st["n_units"]; acc["p_pos"] += st["p_pos"]
            acc["p_neg"] += st["p_neg"]; acc["s_abs"] += st["s_abs"]
            acc["gin"] += float(np.sqrt((gin[1].astype(np.float64) ** 2).sum()) / B)
            acc["gout"] += float(np.sqrt((gout[1].astype(np.float64) ** 2).sum()) / B)
            acc["n"] += 1
            if step % args.log_every == 0:
                now = time.time(); n = acc["n"]
                el = now - t_train
                m = dict(step=step, epoch=prog * args.epochs,
                         progress=prog, lr=lr, loss_per_example=acc["loss"] / (n * B),
                         loss_per_unit=acc["loss"] / max(acc["units"], 1), p_pos=acc["p_pos"] / n,
                         p_neg=acc["p_neg"] / n, abs_score=acc["s_abs"] / n,
                         grad_norm_in=acc["gin"] / n, grad_norm_out=acc["gout"] / n,
                         examples_per_s=ex_win / (now - t_win), examples_seen=n_ex,
                         tokens_seen_raw=done_raw, elapsed_s=el,
                         eta_s=el / max(prog, 1e-9) - el, rss_mb=rss_mb(),
                         win_norm=float(np.linalg.norm(Win, axis=1).mean()),
                         wout_norm=float(np.linalg.norm(Wout, axis=1).mean()),
                         units_per_example=acc["units"] / (n * B))
                hist.append(m)
                if run:
                    run.log({f"train/{k}": v for k, v in m.items()}, step=step)
                log(f"step {step} prog {prog:.3f} lr {lr:.5f} loss/unit {m['loss_per_unit']:.4f} "
                    f"p+ {m['p_pos']:.3f} p- {m['p_neg']:.3f} ex/s {m['examples_per_s']:.0f} eta {m['eta_s']:.0f}s")
                acc = dict(loss=0.0, units=0.0, p_pos=0.0, p_neg=0.0, s_abs=0.0, gin=0.0, gout=0.0, n=0)
                t_win, ex_win = now, 0
            # mid-run eval at evenly spaced progress points
            nxt = (len(evals) + 1) / 6
            if nxt <= prog < 0.999:
                s = evaluate_all(Win, qs, w2i, args.restrict)
                evals.append(dict(step=step, progress=prog, sem=s["sem"]["acc_covered"], syn=s["syn"]["acc_covered"],
                                  all=s["all"]["acc_covered"], rho=s["wordsim_rho"]))
                log(f"[eval] prog {prog:.2f} sem {s['sem']['acc_covered']:.3f} syn {s['syn']['acc_covered']:.3f} "
                    f"all {s['all']['acc_covered']:.3f} wordsim {s['wordsim_rho']:.3f} ({s['eval_s']:.1f}s)")
                if run:
                    run.log({"eval/semantic": s["sem"]["acc_covered"], "eval/syntactic": s["syn"]["acc_covered"],
                             "eval/all": s["all"]["acc_covered"], "eval/wordsim_rho": s["wordsim_rho"],
                             "eval/seconds": s["eval_s"]}, step=step)
            if time.time() - t0 > args.deadline:
                log(f"DEADLINE {args.deadline}s hit at progress {prog:.3f}; stopping and saving (lr had not reached 0)")
                timed_out = True
                break
        if timed_out:
            break
    train_s = time.time() - t_train
    log(f"training done: {step} steps, {n_ex} examples, {train_s:.1f}s, {n_ex / train_s:.0f} ex/s")

    with stage("final eval", 300, log):
        fin = evaluate_all(Win, qs, w2i, None)              # full vocab, covered questions
        fin30 = evaluate_all(Win, qs, w2i, args.restrict)   # top-30k candidates (gensim-style)
        nn = E.neighbors(Win, PROBE, w2i, words)
    for tag, s in (("full-vocab", fin), (f"top-{args.restrict}", fin30)):
        log(f"[final {tag}] sem {s['sem']['acc_covered']:.4f} syn {s['syn']['acc_covered']:.4f} "
            f"all {s['all']['acc_covered']:.4f} | counting uncovered as wrong: all {s['all']['acc_all']:.4f} "
            f"| covered {s['all']['covered']}/{s['all']['total']} | wordsim rho {s['wordsim_rho']:.4f} (n={s['wordsim_n']})")
    for w, l in nn.items():
        log(f"  nn {w}: {' '.join(l)}")
    if run:
        run.summary.update({"final/semantic": fin["sem"]["acc_covered"], "final/syntactic": fin["syn"]["acc_covered"],
                            "final/all": fin["all"]["acc_covered"], "final/all_uncovered_as_wrong": fin["all"]["acc_all"],
                            "final/wordsim_rho": fin["wordsim_rho"], "final/train_seconds": train_s,
                            "final/examples_per_s": n_ex / train_s, "final/timed_out": timed_out})
        for sec, v in fin["per_section"].items():
            run.summary[f"final/section/{sec}"] = v

    np.save(os.path.join(EMBDIR, f"{args.name}.npy"), Win)
    res = dict(args=vars(args), steps=step, examples=n_ex, train_seconds=train_s, timed_out=timed_out,
               vocab=V, tokens=int(len(ids)), final_full=fin, final_top=fin30, neighbors=nn,
               evals=evals, hist=hist)
    json.dump(res, open(os.path.join(LOGDIR, f"{args.name}_results.json"), "w"), indent=1)

    # figures
    h = {k: np.array([x[k] for x in hist]) for k in hist[0]} if hist else None
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    if h is not None:
        ax[0, 0].plot(h["step"], h["loss_per_unit"]); ax[0, 0].set_title("loss per output unit"); ax[0, 0].set_xlabel("step")
        ax[0, 1].plot(h["step"], h["p_pos"], label="positive"); ax[0, 1].plot(h["step"], h["p_neg"], label="negative")
        ax[0, 1].set_title("mean sigmoid score"); ax[0, 1].legend()
        ax[0, 2].plot(h["step"], h["lr"]); ax[0, 2].set_title("learning rate")
        ax[1, 0].plot(h["step"], h["examples_per_s"]); ax[1, 0].set_title("examples / s")
        ax[1, 1].plot(h["step"], h["win_norm"], label="Win"); ax[1, 1].plot(h["step"], h["wout_norm"], label="Wout")
        ax[1, 1].set_title("mean row norm"); ax[1, 1].legend()
    if evals:
        pr = [e["progress"] for e in evals]
        ax[1, 2].plot(pr, [e["sem"] for e in evals], "o-", label="semantic")
        ax[1, 2].plot(pr, [e["syn"] for e in evals], "o-", label="syntactic")
        ax[1, 2].plot(pr, [e["rho"] for e in evals], "s--", label="wordsim rho")
        ax[1, 2].set_title(f"{args.restrict}-word candidates"); ax[1, 2].set_xlabel("training progress"); ax[1, 2].legend()
    fig.suptitle(f"{args.name}: {args.model} / {args.loss}, dim {args.dim}, window {args.window}, {args.epochs} epoch(s)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, f"{args.name}_curves.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    secs = list(fin["per_section"]); vals = [fin["per_section"][s] for s in secs]
    ax.bar(range(len(secs)), vals, color=["#1565C0"] * 5 + ["#EF6C00"] * (len(secs) - 5))
    ax.set_xticks(range(len(secs))); ax.set_xticklabels(secs, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("accuracy (covered questions)"); ax.set_title(f"{args.name}: per-category analogy accuracy (blue semantic, orange syntactic)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, f"{args.name}_sections.png"), dpi=130); plt.close(fig)
    if run:
        run.finish()
    log(f"total wall {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
