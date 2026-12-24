"""In-context-learning probes a ~1e-6-scale model can be measured on. Nothing here assumes the model has the ability; every number comes with a chance / matched control and a CI.
A. Cloze on held-out WikiText-2 (validation split). Passages = disjoint 40-token blocks of val. Target = one block, scored on its tokens 8..39. Prefix = k other blocks (k = 0, 1, 2):
   random blocks vs RELATED blocks (nearest by tf-idf cosine over BPE tokens, blocks adjacent to the target excluded so the topic is shared but the text does not flow into the target).
   The honest quantity is the PAIRED difference loss(random k) - loss(related k): same positions, same length, only the content differs. loss(k=0) vs loss(k>0) mixes in the
   position effect (more tokens of context) and is reported but not used for a claim. Control with a known answer: COPY = prefix is the target itself (induction / copying).
B. Word-scramble tasks (paper section 3.9.2, in miniature): reversed word (RW), all-but-first-and-last letters shuffled (A1), and COPY (x = x, a control that only needs the demos).
   Prompt = header + K demos "scrambled = word" + query "scrambled =", K = 0, 1, 5. Scored by ranking: the true word vs 19 other words of the same length from the top-2000 WikiText-2 train words
   (sum of token log-probs of " word\\n"). Chance = 1/20. Also reported: the model-free prior baseline "pick the most frequent candidate". The paper's word list [Nor09] is not available, WikiText-2 is used instead.
Wilson 95% intervals for accuracies, paired bootstrap for loss differences."""
import re, math, collections, numpy as np
import gpt3 as M, data as D
HEADER = "Please unscramble the letters into a word, and write that word:\n"

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def boot(x, rng, n=2000):
    x = np.asarray(x); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def next_logp(P, cfg, ids, bs=48):  # ids (N,T) int64 right-padded -> (N,T-1) log p(ids[:,t+1] | ids[:,:t+1])
    out = []
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs]; out.append(-M.loss_grads(P, cfg, b[:, :-1], b[:, 1:], None, False)[2]["nll"])
    return np.concatenate(out)

def cloze(P, cfg, va, V, n_targets=300, seed=0, blk=40, skip=8):
    rng = np.random.default_rng(seed); nb = len(va) // blk; B = va[:nb * blk].reshape(nb, blk).astype(np.int64)
    tf = np.zeros((nb, V), np.float32); np.add.at(tf, (np.repeat(np.arange(nb), blk), B.ravel()), 1); df = (tf > 0).sum(0); w = np.log((1 + nb) / (1 + df)) + 1
    X = np.log1p(tf) * w; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    tg = rng.choice(np.arange(2, nb - 2), n_targets, replace=False); res = {}; rows = {}
    def build(cond, t):
        ex = {t - 1, t, t + 1}
        if cond == "k0": pre = []
        elif cond == "copy": pre = [t]
        elif cond.startswith("rand"):
            pre = []
            while len(pre) < int(cond[-1]):
                j = int(rng.integers(0, nb))
                if j not in ex and j not in pre: pre.append(j)
        else:
            sc = X @ X[t]; sc[list(ex)] = -9; pre = [int(j) for j in np.argsort(-sc)[:int(cond[-1])]][::-1]  # most related block sits right before the target
        return np.concatenate([B[j] for j in pre] + [B[t]]), len(pre) * blk
    conds = ["k0", "rand1", "rand2", "rel1", "rel2", "copy"]
    for c in conds:
        seqs = []; offs = []
        for t in tg: s, o = build(c, int(t)); seqs.append(s); offs.append(o)
        L = len(seqs[0]); assert all(len(s) == L for s in seqs) and L <= cfg_maxlen(P), (c, L)
        lp = next_logp(P, cfg, np.stack(seqs)); o = offs[0]; rows[c] = -lp[:, o + skip - 1:o + blk - 1].mean(1)  # nll of target tokens skip..blk-1 (predicted from the position before)
    for c in conds: res[f"cloze_loss_{c}"] = float(rows[c].mean())
    for k in (1, 2):
        m, lo, hi = boot(rows[f"rand{k}"] - rows[f"rel{k}"], rng); res.update({f"cloze_rel_gain_k{k}": m, f"cloze_rel_gain_k{k}_lo": lo, f"cloze_rel_gain_k{k}_hi": hi})
    m, lo, hi = boot(rows["k0"] - rows["copy"], rng); res.update(cloze_copy_gain=m, cloze_copy_gain_lo=lo, cloze_copy_gain_hi=hi)
    res["cloze_n_targets"] = n_targets; res["cloze_target_tokens"] = blk - skip; return res

def cfg_maxlen(P): return P["pos"].shape[0]

def scramble(P, cfg, tk, text, n_items=100, n_cand=20, seed=0, shots=(0, 1, 5)):
    rng = np.random.default_rng(seed); cnt = collections.Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text)); words = [w for w, _ in cnt.most_common(4000) if 5 <= len(w) <= 10][:2000]
    freq = np.array([cnt[w] for w in words], float); by_len = collections.defaultdict(list)
    for i, w in enumerate(words): by_len[len(w)].append(i)
    def a1(w):
        mid = list(w[1:-1])
        for _ in range(20):
            rng.shuffle(mid)
            if "".join(mid) != w[1:-1]: break
        return w[0] + "".join(mid) + w[-1]
    tasks = {"RW": lambda w: w[::-1], "A1": a1, "COPY": lambda w: w}; res = {}; maxlen = cfg_maxlen(P); items = rng.choice(len(words), n_items, replace=False)
    hit = 0
    for wi in items:  # model-free prior: pick the most frequent of the 20 candidates (true word + 19 same-length words)
        cs = [wi] + [int(j) for j in rng.choice([j for j in by_len[len(words[wi])] if j != wi], n_cand - 1, replace=False)]; hit += int(np.argmax(freq[cs]) == 0)
    res["scramble_prior_baseline_acc"] = hit / len(items)
    enc = lambda s: tk.encode(s).astype(np.int64)
    for name, f in tasks.items():
        for K in shots:
            correct = 0; ranks = []; skipped = 0
            for wi in items:
                w = words[wi]; others = [j for j in range(len(words)) if j != wi]; demo = rng.choice(others, K, replace=False) if K else []
                prefix = HEADER + "".join(f"{f(words[j])} = {words[j]}\n" for j in demo) + f"{f(w)} ="
                cands = [wi] + [int(j) for j in rng.choice([j for j in by_len[len(w)] if j != wi], n_cand - 1, replace=False)]
                pids = enc(prefix); seqs = []; starts = []
                for j in cands: cid = enc(f" {words[j]}\n"); seqs.append(np.concatenate([pids, cid])); starts.append(len(pids))
                L = max(len(s) for s in seqs)
                if L > maxlen: skipped += 1; continue
                arr = np.zeros((len(seqs), L), np.int64)
                for r, s in enumerate(seqs): arr[r, :len(s)] = s
                lp = next_logp(P, cfg, arr); sc = np.array([lp[r, starts[r] - 1:len(seqs[r]) - 1].sum() for r in range(len(seqs))])
                ranks.append(int((sc > sc[0]).sum())); correct += ranks[-1] == 0
            n = len(ranks); lo, hi = wilson(correct, n) if n else (0, 0); key = f"scramble_{name}_k{K}"
            res.update({key + "_acc": correct / max(n, 1), key + "_lo": lo, key + "_hi": hi, key + "_n": n, key + "_mean_rank": float(np.mean(ranks)) if ranks else float("nan"), key + "_skipped_too_long": skipped})
    res["scramble_chance"] = 1 / n_cand; return res

def run_icl(P, cfg, va, tk, V, cache, smoke=False):
    n_t, n_i = (24, 8) if smoke else (300, 100); out = cloze(P, cfg, va, V, n_t); out.update(scramble(P, cfg, tk, D.fetch("train", cache), n_i)); return out
