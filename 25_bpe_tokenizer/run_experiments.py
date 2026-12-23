"""
Real runs for 25_bpe_tokenizer on Europarl de-en (see data.py).

  python run_experiments.py --smoke     tiny pass through EVERY code path (offline wandb,
                                        figures to a temp dir); run before each full run
  python run_experiments.py             full run: learn de / en / joint, evaluate, figures

Stages: bench (naive vs fast timing) -> learn_{de,en,joint} (live wandb per merge)
-> eval (compression, OOV, consistency, wandb) -> figures.
Every learn stage gets a deadline; the whole run has one (--deadline-min).
"""
import argparse
import collections
import json
import os
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bpe
from data import load

HERE = os.path.dirname(os.path.abspath(__file__))
ENTITY, PROJECT, GROUP = "srjnupadhyay-pune-university", "papers-from-scratch", "25_bpe_tokenizer"


def init_wandb(name, config, smoke):
    import wandb
    mode = "offline" if smoke else os.environ.get("WANDB_MODE", "online")
    try:
        run = wandb.init(project=PROJECT, entity=ENTITY, group=GROUP, name=name, config=config,
                         mode=mode, settings=wandb.Settings(init_timeout=60))
    except Exception as e:  # fall back, and say so in the log
        print(f"wandb online failed ({e!r}); using offline", flush=True)
        run = wandb.init(project=PROJECT, entity=ENTITY, group=GROUP, name=name, config=config, mode="offline")
    print(f"wandb {name}: mode={run.settings.mode} url={getattr(run, 'url', None)}", flush=True)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--deadline-min", type=float, default=40)
    ap.add_argument("--n-sep", type=int, default=20000)    # merges per language, separate
    ap.add_argument("--n-joint", type=int, default=30000)  # paper ratio 89.5k/59.5k ~ 1.5
    args = ap.parse_args()
    t_start = time.time()
    run_deadline = t_start + args.deadline_min * 60
    smoke = args.smoke
    n_lines = 3000 if smoke else 200_000
    n_held = 500 if smoke else 10_000
    n_sep, n_joint = (150, 200) if smoke else (args.n_sep, args.n_joint)
    ks = [20, 50, 100, 150] if smoke else [100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]
    ks_train = ks[-2:] if smoke else [500, 2000, 8000, 20000]
    figdir = tempfile.mkdtemp() if smoke else os.path.join(HERE, "figures")
    logdir = tempfile.mkdtemp() if smoke else os.path.join(HERE, "logs")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(logdir, exist_ok=True)
    print(f"smoke={smoke} lines={n_lines} held={n_held} merges sep={n_sep} joint={n_joint} out={figdir}", flush=True)

    # ---------------------------------------------------------------- data
    train, held = {}, {}
    for lg in ("de", "en"):
        train[lg], held[lg] = load(lg, n_lines, n_held)
    counts = {lg: bpe.count_words(train[lg]) for lg in train}
    held_tok = {lg: [w for l in held[lg] for w in bpe.pretokenize(l)] for lg in held}
    counts["joint"] = counts["de"] + counts["en"]
    chars = {lg: {c for w in counts[lg] for c in w} for lg in counts}
    info = {lg: dict(train_tokens=sum(counts[lg].values()), train_types=len(counts[lg]),
                     held_tokens=len(held_tok[lg]) if lg in held_tok else None, n_chars=len(chars[lg]))
            for lg in counts}
    print(json.dumps(info), flush=True)

    # --------------------------------------------- bench: naive vs incremental
    wf = dict(counts["de"].most_common(3000 if not smoke else 300))
    nb = 60 if smoke else 200
    t = time.time(); a, _ = bpe.learn_bpe_naive(wf, nb); t_naive = time.time() - t
    t = time.time(); b, _ = bpe.learn_bpe(wf, nb); t_fast = time.time() - t
    assert a == b, "naive and fast learners disagree in the benchmark"
    bench = dict(words=len(wf), merges=nb, naive_s=round(t_naive, 2), fast_s=round(t_fast, 3),
                 speedup=round(t_naive / max(t_fast, 1e-9), 1))
    print("bench", bench, flush=True)

    # ------------------------------------------------------------- learn
    merges, mfreqs, curves = {}, {}, {}
    for name, n_m in (("de", n_sep), ("en", n_sep), ("joint", n_joint)):
        run = init_wandb(f"learn_{name}", dict(lang=name, merges=n_m, lines=n_lines, smoke=smoke, **info[name]), smoke)
        sym0 = len(chars[name]) + 1
        rec = collections.defaultdict(list)

        def cb(i, pair, freq, touched, heap_size, secs, _run=run, _sym0=sym0, _rec=rec, _name=name):
            _rec["freq"].append(freq); _rec["touched"].append(touched); _rec["secs"].append(secs)
            if i <= 500 or i % 25 == 0:
                _run.log({"learn/merge_index": i, "learn/pair_freq": freq, "learn/log10_pair_freq": float(np.log10(freq)),
                          "learn/vocab_size": _sym0 + i, "learn/words_touched": touched, "learn/heap_size": heap_size,
                          "learn/elapsed_s": secs, "learn/merges_per_s": i / max(secs, 1e-9),
                          "learn/new_symbol_len": len("".join(pair)), "learn/pair_left_len": len(pair[0]),
                          "learn/pair_right_len": len(pair[1])}, step=i)

        dl = min(run_deadline, time.time() + (60 if smoke else 20 * 60))
        t = time.time()
        merges[name], mfreqs[name] = bpe.learn_bpe(counts[name], n_m, callback=cb, deadline=dl)
        secs = time.time() - t
        curves[name] = dict(rec)
        print(f"learn {name}: {len(merges[name])}/{n_m} merges in {secs:.1f}s", flush=True)
        assert len(merges[name]) == n_m or time.time() > dl, "stopped early without deadline"
        bpe.save_merges(merges[name], os.path.join(logdir, f"merges_{name}.txt"))
        run.summary.update({"learn/total_secs": secs, "learn/merges_done": len(merges[name])})
        run.finish()

    enc = {"de_sep": bpe.BPE(merges["de"]), "en_sep": bpe.BPE(merges["en"]), "joint": bpe.BPE(merges["joint"])}

    # -------------------------------------------------------------- eval
    run = init_wandb("eval", dict(ks=ks, smoke=smoke, bench=bench), smoke)
    res = collections.defaultdict(dict)  # res[setting][k] -> metrics
    settings = [("de", "sep", enc["de_sep"]), ("en", "sep", enc["en_sep"]),
                ("de", "joint", enc["joint"]), ("en", "joint", enc["joint"])]
    held_types = {lg: collections.Counter(held_tok[lg]) for lg in held_tok}
    for lg, mode, e in settings:
        key = f"{lg}_{mode}"
        for k in ks:
            if k > len(e.merges):
                continue
            t = time.time()
            n_sym = 0
            piece_hist = collections.Counter()
            for w, c in held_types[lg].items():
                p = len(e.encode_word(w, k)); n_sym += p * c; piece_hist[min(p, 10)] += c
            t_enc = time.time() - t
            ntok = len(held_tok[lg])
            nchar = sum(len(w) * c for w, c in held_types[lg].items())
            unseen = [(w, c) for w, c in held_types[lg].items() if counts[lg][w] == 0]
            unseen_tok = sum(c for _, c in unseen)
            unseen_pieces = sum(len(e.encode_word(w, k)) * c for w, c in unseen)
            unk_char = sum(c for w, c in held_types[lg].items() if not set(w) <= chars[lg if mode == "sep" else "joint"])
            V = len(chars[lg if mode == "sep" else "joint"]) + 1 + k
            top = {w for w, _ in counts[lg].most_common(V)}
            word_oov = sum(c for w, c in held_types[lg].items() if w not in top) / ntok
            r = dict(k=k, vocab_nominal=V, tokens_per_word=n_sym / ntok, chars_per_symbol=(nchar + ntok) / n_sym,
                     word_level_oov=word_oov, bpe_unk_char_rate=unk_char / ntok, unseen_word_rate=unseen_tok / ntok,
                     unseen_pieces_per_word=unseen_pieces / max(unseen_tok, 1), single_symbol_frac=piece_hist[1] / ntok,
                     enc_secs=t_enc, held_symbols=n_sym)
            if k in ks_train:
                tr_sym = collections.Counter()
                for w, c in counts[lg].items():
                    for s in e.encode_word(w, k):
                        tr_sym[s] += c
                r.update(train_vocab_used=len(tr_sym), singleton_symbol_frac=sum(v == 1 for v in tr_sym.values()) / len(tr_sym))
            res[key][k] = r
            run.log({f"eval/{key}/{m}": v for m, v in r.items() if m != "k"} | {"eval/k": k})
        print(key, {k: round(v["tokens_per_word"], 3) for k, v in res[key].items()}, flush=True)

    # consistency: identical-surface words present in both languages (names, loanwords)
    shared = sorted(w for w in counts["de"].keys() & counts["en"].keys() if w.isalpha() and len(w) >= 4)
    kmax = min(n_sep, len(enc["de_sep"].merges))
    same_sep = sum(enc["de_sep"].encode_word(w, kmax) == enc["en_sep"].encode_word(w, kmax) for w in shared) / len(shared)
    same_joint = sum(enc["joint"].encode_word(w, kmax) == enc["joint"].encode_word(w, kmax) for w in shared) / len(shared)
    # vocabulary actually used across both training texts
    def used(encs, k):
        s = set()
        for (lg, e) in encs:
            for w in counts[lg]:
                s.update(e.encode_word(w, k))
        return len(s)
    v_sep_union = used([("de", enc["de_sep"]), ("en", enc["en_sep"])], kmax)
    v_sep_each = {lg: used([(lg, enc[f"{lg}_sep"])], kmax) for lg in ("de", "en")}
    v_joint_each = {lg: used([(lg, enc["joint"])], kmax) for lg in ("de", "en")}
    v_joint_union = used([("de", enc["joint"]), ("en", enc["joint"])], kmax)
    joint = dict(shared_words=len(shared), k=kmax, same_segmentation_separate=same_sep, same_segmentation_joint=same_joint,
                 vocab_union_separate=v_sep_union, vocab_union_joint=v_joint_union, vocab_each_separate=v_sep_each,
                 vocab_each_joint=v_joint_each)
    # symbols that occur in both languages' segmentations (separate encoders)
    syms = {lg: {s for w in counts[lg] for s in enc[f"{lg}_sep"].encode_word(w, kmax)} for lg in ("de", "en")}
    joint["shared_symbols_separate"] = len(syms["de"] & syms["en"])
    print("joint-vs-separate", json.dumps(joint), flush=True)
    run.log({"joint/same_seg_separate": same_sep, "joint/same_seg_joint": same_joint,
             "joint/vocab_union_separate": v_sep_union, "joint/vocab_union_joint": v_joint_union,
             "bench/naive_s": bench["naive_s"], "bench/fast_s": bench["fast_s"], "bench/speedup": bench["speedup"]})
    run.summary.update({"total_secs": time.time() - t_start})
    run.finish()

    # example segmentations (held-out words never seen in training)
    ex_words = [w for w, _ in held_types["de"].most_common() if counts["de"][w] == 0 and w.isalpha() and len(w) >= 14][:8]
    ex_words += [w for w, _ in held_types["en"].most_common() if counts["en"][w] == 0 and w.isalpha() and len(w) >= 12][:6]
    ex_k = [k for k in (ks[1], ks[3], ks[-1])]
    examples = []
    for w in ex_words:
        lg = "de" if w in held_types["de"] and counts["de"][w] == 0 and w not in held_types["en"] else "en"
        e = enc[f"{lg}_sep"]
        examples.append(dict(word=w, lang=lg, **{f"k={k}": " ".join(e.encode_word(w, k)) for k in ex_k}))

    out = dict(info=info, bench=bench, res={s: {str(k): v for k, v in d.items()} for s, d in res.items()},
               joint=joint, examples=examples, total_secs=time.time() - t_start,
               top_merges={n: [(a, b, f) for (a, b), f in zip(merges[n][:25], mfreqs[n][:25])] for n in merges})
    with open(os.path.join(logdir, "results.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ------------------------------------------------------------ figures
    col = {"de_sep": "C0", "en_sep": "C1", "de_joint": "C2", "en_joint": "C3"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s, d in res.items():
        ax[0].plot([v["vocab_nominal"] for v in d.values()], [v["tokens_per_word"] for v in d.values()], "o-", c=col[s], label=s)
        ax[1].plot([v["vocab_nominal"] for v in d.values()], [v["chars_per_symbol"] for v in d.values()], "o-", c=col[s], label=s)
    ax[0].set(xscale="log", xlabel="vocabulary size (chars + merges)", ylabel="symbols per word, held-out", title="Sequence length vs vocabulary size")
    ax[1].set(xscale="log", xlabel="vocabulary size (chars + merges)", ylabel="characters per symbol (compression)", title="Compression vs vocabulary size")
    ax[0].legend(); ax[0].axhline(1, c="gray", ls=":")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "vocab_vs_seqlen.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, c in zip(("de", "en", "joint"), ("C0", "C1", "C4")):
        ax[0].loglog(range(1, len(curves[n]["freq"]) + 1), curves[n]["freq"], c=c, label=n, lw=1)
        ax[1].semilogy(range(1, len(curves[n]["touched"]) + 1), np.maximum(curves[n]["touched"], 1), c=c, lw=0.4, label=n)
    ax[0].set(xlabel="merge index", ylabel="frequency of merged pair", title="Merge frequency curve")
    ax[1].set(xlabel="merge index", ylabel="words rewritten by this merge", title="Work per merge (incremental update)")
    ax[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(figdir, "merge_freq_curve.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lg, c in (("de", "C0"), ("en", "C1")):
        d = res[f"{lg}_sep"]
        x = [v["vocab_nominal"] for v in d.values()]
        ax[0].plot(x, [100 * v["word_level_oov"] for v in d.values()], "o-", c=c, label=f"{lg} word-level (top-V words)")
        ax[0].plot(x, [100 * v["bpe_unk_char_rate"] for v in d.values()], "s--", c=c, label=f"{lg} BPE (token has unseen char)")
        ax[1].plot(x, [v["unseen_pieces_per_word"] for v in d.values()], "o-", c=c, label=lg)
    ax[0].set(xscale="log", xlabel="vocabulary size", ylabel="% held-out tokens out of vocabulary", title="OOV rate vs vocabulary size")
    ax[1].set(xscale="log", xlabel="vocabulary size", ylabel="pieces per unseen word", title="Held-out words unseen in training")
    ax[0].legend(fontsize=7); ax[1].legend(); fig.tight_layout(); fig.savefig(os.path.join(figdir, "oov_vs_vocab.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 0.45 * len(examples) + 1.2))
    ax.axis("off")
    rows = [[e["word"], e["lang"]] + [e[f"k={k}"] for k in ex_k] for e in examples]
    tb = ax.table(cellText=rows, colLabels=["unseen word", "lang"] + [f"{k} merges" for k in ex_k], loc="center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(7); tb.auto_set_column_width(list(range(5)))
    ax.set_title("Segmentation of held-out words never seen in training ('</w>' = end of word)", fontsize=9)
    fig.savefig(os.path.join(figdir, "segmentation_examples.png"), dpi=130, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ax[0].bar(["separate", "joint"], [100 * same_sep, 100 * same_joint], color=["C0", "C2"])
    ax[0].set(ylabel="% identical segmentation", title=f"Same word, both languages\n({len(shared)} shared alphabetic words)")
    ax[1].bar(["separate\n(union)", "joint\n(union)"], [v_sep_union, v_joint_union], color=["C0", "C2"])
    ax[1].set(ylabel="distinct symbols used, de+en text", title="Total vocabulary")
    ks_ = [k for k in ks if k in res["de_sep"] and k in res["de_joint"]]
    for lg, c in (("de", "C0"), ("en", "C1")):
        ax[2].plot(ks_, [res[f"{lg}_joint"][k]["tokens_per_word"] - res[f"{lg}_sep"][k]["tokens_per_word"] for k in ks_], "o-", c=c, label=lg)
    ax[2].axhline(0, c="gray", ls=":"); ax[2].set(xscale="log", xlabel="merges", ylabel="joint minus separate (symbols/word)", title="Cost in sequence length")
    ax[2].legend(); fig.tight_layout(); fig.savefig(os.path.join(figdir, "joint_vs_separate.png"), dpi=130); plt.close(fig)

    print(f"done in {time.time() - t_start:.0f}s", flush=True)
    assert time.time() < run_deadline + 60, "whole-run deadline exceeded"


if __name__ == "__main__":
    main()
