"""Real text for the GPT-2 LM: WikiText-2 (raw) from the HF parquet files, tokenized with a byte-level BPE in the style of GPT-2 section 2.2:
bytes are the base vocabulary (256), merges never cross character categories (letters / digits / other / whitespace), and a single space attaches to the
start of the following word. Vocabulary = 256 + n_merges. Learned on the train split only. Pair counts are kept incrementally (pair -> word index, as in
25_bpe_tokenizer/bpe.py learn_bpe) but over byte ids, with no end-of-word marker (25_bpe is word-level with </w>, so it can not be reused as is).
python data.py CACHE_DIR [n_merges] : download, learn, encode, save tokens.npz + baselines.json (unigram / bigram on the same tokens)."""
import os, re, json, math, collections, subprocess, urllib.request, numpy as np
HF = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/%s/wikitext-2-raw-v1/%s-00000-of-0000%d.parquet"
SOURCES = {"train": [HF % ("main", "train", 1), "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/train/0000.parquet"],
           "validation": [HF % ("main", "validation", 1), "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/validation/0000.parquet"]}
PRE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")  # GPT-2's pretokenizer (python re has no \p{L}, [^\W\d_] = letters)

def fetch(split, cache):
    os.makedirs(cache, exist_ok=True); path = f"{cache}/wt2_{split}.parquet"
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        err = []
        for u in SOURCES[split]:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "pfs20"}), timeout=60) as r, open(path + ".tmp", "wb") as f: f.write(r.read())
                    os.replace(path + ".tmp", path); break
                except Exception as e:  # python's own cert store can be missing (macOS python.org build): fall back to curl
                    err.append(f"{u}: {e}")
                    if subprocess.run(["curl", "-sfL", "-m", "120", "-o", path + ".tmp", u]).returncode == 0: os.replace(path + ".tmp", path); break
            if os.path.exists(path): break
        if not os.path.exists(path): raise RuntimeError("could not download WikiText-2: " + " | ".join(err[-3:]))
    import pyarrow.parquet as pq
    return "".join(pq.read_table(path).column("text").to_pylist())  # lines already end in \n

def learn(text, n_merges):
    wf = collections.Counter(w.encode() for w in PRE.findall(text)); words = [list(w) for w in wf]; fr = list(wf.values())
    stats = collections.defaultdict(int); index = collections.defaultdict(set)
    for i, (w, f) in enumerate(zip(words, fr)):
        for p in zip(w, w[1:]): stats[p] += f; index[p].add(i)
    merges = []
    for m in range(n_merges):
        if not stats: break
        best = max(stats, key=lambda p: (stats[p], p)); new = 256 + m; merges.append(best)
        for i in list(index.pop(best, ())):
            w = words[i]; f = fr[i]; out = []; j = 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]: out.append(new); j += 2
                else: out.append(w[j]); j += 1
            if out == w: continue  # stale index entry
            for p in zip(w, w[1:]):
                stats[p] -= f
                if stats[p] <= 0: del stats[p]
            for p in zip(out, out[1:]): stats[p] += f; index[p].add(i)
            words[i] = out
        stats.pop(best, None)
    return merges

class BBPE:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]; self.rank = {p: i for i, p in enumerate(self.merges)}; self.V = 256 + len(self.merges); self.cache = {}
        self.bytes_of = [bytes([i]) for i in range(256)]
        for a, b in self.merges: self.bytes_of.append(self.bytes_of[a] + self.bytes_of[b])
    def word(self, w):
        r = self.cache.get(w)
        if r is None:
            s = list(w)
            while len(s) > 1:
                cand = [(self.rank[p], i) for i, p in enumerate(zip(s, s[1:])) if p in self.rank]
                if not cand: break
                rk, _ = min(cand); pair = self.merges[rk]; out = []; j = 0
                while j < len(s):
                    if j < len(s) - 1 and (s[j], s[j + 1]) == pair: out.append(256 + rk); j += 2
                    else: out.append(s[j]); j += 1
                s = out
            r = self.cache[w] = s
        return r
    def encode(self, text): return np.array([t for w in PRE.findall(text) for t in self.word(w.encode())], dtype=np.int32)
    def decode(self, ids): return b"".join(self.bytes_of[i] for i in ids).decode("utf-8", errors="replace")

def lm_baselines(tr, va, V, n_bytes_val):
    """unigram (add-1) and interpolated bigram p(w|prev) = (c(prev,w) + a*uni(w)) / (c(prev) + a), a chosen on the last 10% of train with counts from the first 90%."""
    def uni(t): c = np.bincount(t, minlength=V) + 1.0; return c / c.sum()
    def bigc(t): c = np.zeros((V, V), np.float64); np.add.at(c, (t[:-1], t[1:]), 1); return c
    def bi_nll(c, u, a, t):
        rs = c.sum(1); p = (c[t[:-1], t[1:]] + a * u[t[1:]]) / (rs[t[:-1]] + a); return float(-np.log(p).mean())
    cut = int(len(tr) * 0.9); u90, c90 = uni(tr[:cut]), bigc(tr[:cut]); alphas = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]; sc = {a: bi_nll(c90, u90, a, tr[cut:]) for a in alphas}; a = min(sc, key=sc.get)
    u, c = uni(tr), bigc(tr); un = float(-np.log(u[va]).mean()); bn = bi_nll(c, u, a, va); nb = n_bytes_val; tot = lambda nll: nll * (len(va) - 0) / nb / math.log(2)
    return dict(unigram_val_nll=un, unigram_val_ppl=math.exp(un), unigram_val_bpb=tot(un), bigram_alpha=a, bigram_val_nll=bn, bigram_val_ppl=math.exp(bn), bigram_val_bpb=tot(bn),
                uniform_val_ppl=float(V), bigram_alpha_scores={str(k): v for k, v in sc.items()}, val_tokens=int(len(va)), val_bytes=int(nb))

def prepare(cache="data", n_merges=768):
    path = f"{cache}/tokens_{n_merges}.npz"
    if os.path.exists(path):
        z = np.load(path); return z["train"], z["val"], [tuple(m) for m in z["merges"]], int(z["val_bytes"]), int(z["train_bytes"])
    trt, vat = fetch("train", cache), fetch("validation", cache); merges = learn(trt, n_merges); tk = BBPE(merges)
    tr, va = tk.encode(trt), tk.encode(vat); assert tk.decode(va) == vat, "BPE round trip failed"
    np.savez(path, train=tr, val=va, merges=np.array(merges), val_bytes=len(vat.encode()), train_bytes=len(trt.encode())); return tr, va, merges, len(vat.encode()), len(trt.encode())

if __name__ == "__main__":
    import sys; cache = sys.argv[1] if len(sys.argv) > 1 else "data"; nm = int(sys.argv[2]) if len(sys.argv) > 2 else 768; out = sys.argv[3] if len(sys.argv) > 3 else "logs"; os.makedirs(out, exist_ok=True)
    tr, va, merges, vb, tb = prepare(cache, nm); V = 256 + len(merges); tk = BBPE(merges); b = lm_baselines(tr, va, V, vb)
    st = dict(V=V, train_tokens=int(len(tr)), train_bytes=tb, bytes_per_token_train=tb / len(tr), bytes_per_token_val=vb / len(va), **b)
    print(json.dumps(st, indent=1)); json.dump(dict(stats=st, first_merges=[tk.bytes_of[256 + i].decode("utf-8", "replace") for i in range(40)], last_merges=[tk.bytes_of[256 + i].decode("utf-8", "replace") for i in range(len(merges) - 20, len(merges))]), open(f"{out}/data_stats.json", "w"), indent=1)
