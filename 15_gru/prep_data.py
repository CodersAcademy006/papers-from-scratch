"""Shared small parallel corpus for 15 GRU / 16 Seq2Seq / 17 Bahdanau: Europarl v7 de-en, sentence pairs of 3-10 words
on both sides, lowercased, regex word-tokenised. Real data only; takes the Europarl files the BPE paper (25) downloaded."""
import re, sys, json, collections, numpy as np
src = sys.argv[1]  # dir with de.txt and en.txt
tok = lambda s: re.findall(r"\w+|[^\w\s]", s.lower())
de = open(f"{src}/de.txt", encoding="utf8").read().split("\n"); en = open(f"{src}/en.txt", encoding="utf8").read().split("\n")
pairs, seen = [], set()
for d, e in zip(de, en):
    td, te = tok(d), tok(e)
    if 3 <= len(td) <= 10 and 3 <= len(te) <= 10 and (tuple(td), tuple(te)) not in seen:
        seen.add((tuple(td), tuple(te))); pairs.append((td, te))
rng = np.random.default_rng(0); idx = rng.permutation(len(pairs)); pairs = [pairs[i] for i in idx]
n_test = 2000; test, val, train = pairs[:n_test], pairs[n_test:2 * n_test], pairs[2 * n_test:]
def vocab(side, k=4000):
    c = collections.Counter(w for p in train for w in p[side]); return ["<pad>", "<s>", "</s>", "<unk>"] + [w for w, _ in c.most_common(k - 4)]
vs, vt = vocab(0), vocab(1)
for name, part in (("train", train), ("val", val), ("test", test)):
    with open(f"15_gru/data/{name}.tsv", "w", encoding="utf8") as f:
        for d, e in part: f.write(" ".join(d) + "\t" + " ".join(e) + "\n")
json.dump(dict(src=vs, tgt=vt), open("15_gru/data/vocab.json", "w"))
cov = lambda side, v: np.mean([w in set(v) for p in train for w in p[side]])
print(dict(n_all=len(pairs), train=len(train), val=len(val), test=len(test), src_cov=round(cov(0, vs), 4), tgt_cov=round(cov(1, vt), 4),
           mean_len_src=np.mean([len(p[0]) for p in train]), mean_len_tgt=np.mean([len(p[1]) for p in train])))
