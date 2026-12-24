"""Real text for BERT pre-training: WikiText-2 (raw) downloaded from the HF parquet files, word-level lowercase vocab, sentence pairs for NSP, 15% / 80-10-10 masking.
Special ids: 0 PAD, 1 UNK, 2 CLS, 3 SEP, 4 MASK. Normal tokens start at 5. Nothing here reads a local path outside `cache`."""
import os, re, collections, subprocess, urllib.request, numpy as np
PAD, UNK, CLS, SEP, MASK, NSPEC = 0, 1, 2, 3, 4, 5
HF = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/%s/wikitext-2-raw-v1/%s-00000-of-0000%d.parquet"
SOURCES = {"train": [HF % ("main", "train", 1), "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/train/0000.parquet"],
           "validation": [HF % ("main", "validation", 1), "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/validation/0000.parquet"]}

def fetch(split, cache):
    os.makedirs(cache, exist_ok=True); path = f"{cache}/wt2_{split}.parquet"
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        err = []
        for u in SOURCES[split]:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "pfs19"}), timeout=60) as r, open(path + ".tmp", "wb") as f: f.write(r.read())
                    os.replace(path + ".tmp", path); break
                except Exception as e:  # python's own cert store can be missing (macOS python.org build): fall back to curl
                    err.append(f"{u}: {e}")
                    if subprocess.run(["curl", "-sfL", "-m", "120", "-o", path + ".tmp", u]).returncode == 0: os.replace(path + ".tmp", path); break
            if os.path.exists(path): break
        if not os.path.exists(path): raise RuntimeError("could not download WikiText-2: " + " | ".join(err[-3:]))
    import pyarrow.parquet as pq
    return pq.read_table(path).column("text").to_pylist()

def paragraphs(lines):
    """Lines -> list of paragraphs, each a list of sentences, each a list of lowercase word/punct tokens. Headings are dropped, paragraphs need >= 2 sentences."""
    out = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("="): continue
        s = s.lower().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        sents, cur = [], []
        for t in re.findall(r"\w+|[^\w\s]", s):
            cur.append(t)
            if t in (".", "!", "?"): sents.append(cur); cur = []
        if cur: sents.append(cur)
        sents = [x for x in sents if len(x) >= 4]
        if len(sents) >= 2: out.append(sents)
    return out

class Corpus:
    def __init__(self, cache="data", vocab=8000):
        tr, va = paragraphs(fetch("train", cache)), paragraphs(fetch("validation", cache))
        cnt = collections.Counter(t for p in tr for s in p for t in s); self.itos = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [w for w, _ in cnt.most_common(vocab - NSPEC)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}; self.V = len(self.itos)
        enc = lambda ps: [[[self.stoi.get(t, UNK) for t in s] for s in p] for p in ps]
        self.train, self.val = enc(tr), enc(va)
        self.flat_train = [s for p in self.train for s in p]; freq = np.bincount([i for s in self.flat_train for i in s], minlength=self.V).astype(float); freq[:NSPEC] = 0; self.unigram = freq / freq.sum()
        self.stats = dict(train_paras=len(tr), val_paras=len(va), train_tokens=sum(len(s) for p in self.train for s in p), vocab=self.V,
                          unk_rate=float(np.mean([i == UNK for p in self.train for s in p for i in s])), train_sents=sum(len(p) for p in self.train))

def make_example(paras, flat, rng, V, maxlen):
    """One NSP pair + masking. label 0 = IsNext, 1 = NotNext (random sentence from anywhere in the corpus)."""
    while True:
        p = paras[rng.integers(len(paras))]; i = rng.integers(len(p) - 1)
        a = list(p[i]); nl = int(rng.random() < 0.5); b = list(p[i + 1]) if nl == 0 else list(flat[rng.integers(len(flat))])
        while len(a) + len(b) > maxlen - 3: (a if len(a) > len(b) else b).pop()
        ids = [CLS] + a + [SEP] + b + [SEP]; seg = [0] * (len(a) + 2) + [1] * (len(b) + 1)
        cand = [j for j, t in enumerate(ids) if t >= NSPEC]
        if len(cand) >= 2: break
    n = max(1, int(round(0.15 * len(cand)))); pos = rng.choice(cand, n, replace=False); r = rng.random(n); lab = [ids[j] for j in pos]; kind = np.where(r < .8, 0, np.where(r < .9, 1, 2))
    for j, k in zip(pos, kind):
        if k == 0: ids[j] = MASK
        elif k == 1: ids[j] = int(rng.integers(NSPEC, V))
    return ids, seg, pos, lab, kind, nl

def collate(exs):
    B = len(exs); T = max(len(e[0]) for e in exs); ids = np.zeros((B, T), int); seg = np.zeros((B, T), int); am = np.zeros((B, T)); mb, mp, ml, mk, nl = [], [], [], [], []
    for b, (i, s, pos, lab, kind, n) in enumerate(exs):
        ids[b, :len(i)] = i; seg[b, :len(s)] = s; am[b, :len(i)] = 1; mb += [b] * len(pos); mp += list(pos); ml += lab; mk += list(kind); nl.append(n)
    return dict(ids=ids, seg=seg, am=am, mb=np.array(mb), mp=np.array(mp), ml=np.array(ml), kind=np.array(mk), nl=np.array(nl))

def train_batch(C, rng, bs, maxlen, flat=None):
    flat = flat or C.flat_train; return collate([make_example(C.train, flat, rng, C.V, maxlen) for _ in range(bs)])
def val_batches(C, n, bs, maxlen, seed=123):
    rng = np.random.default_rng(seed); flat = [s for p in C.val for s in p]; exs = [make_example(C.val, flat, rng, C.V, maxlen) for _ in range(n)]
    return [collate(exs[i:i + bs]) for i in range(0, n, bs)]
