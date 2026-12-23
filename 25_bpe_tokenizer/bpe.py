"""
Byte Pair Encoding for word segmentation (Sennrich, Haddow, Birch 2015,
arXiv:1508.07909), pure Python.

Three things live here:
  learn_bpe_naive  Algorithm 1 from the paper, transcribed line by line
                   (get_stats / merge_vocab with the regex).
  learn_bpe        same result, incremental pair statistics + lazy heap.
  BPE              encode / decode with a learned merge list.

end-of-word handling (eow):
  "separate"  paper: word = chars + the symbol '</w>' (Fig. 1 merges 'r' + '</w>').
  "fused"     subword-nmt: the last char already carries the marker ('r</w>').
              Only here so the merge list can be compared with subword-nmt.

Tie-break: Algorithm 1 uses max(pairs, key=pairs.get), i.e. the first max in
dict order. That depends on insertion order, which an incremental learner
cannot reproduce cheaply, so both learners here use the order
(freq, pair) max, same as subword-nmt. See JOURNAL entry 4.
"""
import collections
import heapq
import re
import time

EOW = "</w>"
_PRETOK = re.compile(r"\w+|[^\w\s]")


def pretokenize(line):
    return _PRETOK.findall(line)


def count_words(lines):
    c = collections.Counter()
    for ln in lines:
        c.update(pretokenize(ln))
    return c


def init_symbols(word, eow="separate"):
    if eow == "separate":
        return tuple(word) + (EOW,)
    return tuple(word[:-1]) + (word[-1] + EOW,)


def merge_seq(seq, pair):
    """Replace non-overlapping occurrences of pair, left to right (what the
    regex in the paper's merge_vocab does)."""
    a, b = pair
    out, i, n = [], 0, len(seq)
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


# ---------------------------------------------------------------- Algorithm 1
def learn_bpe_naive(word_freqs, num_merges, eow="separate", tiebreak="max_pair"):
    """Algorithm 1, verbatim structure. tiebreak 'paper' = first max in dict
    order (as printed), 'max_pair' = max (freq, pair) like the fast learner."""
    vocab = {" ".join(init_symbols(w, eow)): f for w, f in word_freqs.items()}

    def get_stats(vocab):
        pairs = collections.defaultdict(int)
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[symbols[i], symbols[i + 1]] += freq
        return pairs

    def merge_vocab(pair, v_in):
        v_out = {}
        bigram = re.escape(" ".join(pair))
        p = re.compile(r"(?<!\S)" + bigram + r"(?!\S)")
        for word in v_in:
            w_out = p.sub("".join(pair), word)
            v_out[w_out] = v_in[word]
        return v_out

    merges, freqs = [], []
    for _ in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        if tiebreak == "paper":
            best = max(pairs, key=pairs.get)
        else:
            best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        freqs.append(pairs[best])
        vocab = merge_vocab(best, vocab)
    return merges, freqs


# ------------------------------------------------------------ fast learner
class _Rev:
    """heap key that makes the lexicographically LARGER pair pop first."""
    __slots__ = ("p",)

    def __init__(self, p):
        self.p = p

    def __lt__(self, o):
        return self.p > o.p


def learn_bpe(word_freqs, num_merges, eow="separate", min_freq=1, callback=None,
              deadline=None):
    """Incremental version: pair->count dict, pair->{word ids} index, max-heap
    with lazy deletion. Per merge only words containing the pair are touched.
    callback(i, pair, freq, n_words_touched, heap_size, secs) is called per merge
    (used for live wandb logging). deadline = time.time() limit; stops cleanly."""
    words = [init_symbols(w, eow) for w in word_freqs]
    freqs = list(word_freqs.values())
    stats = collections.defaultdict(int)
    index = collections.defaultdict(set)
    for wid, (sym, f) in enumerate(zip(words, freqs)):
        for p in zip(sym, sym[1:]):
            stats[p] += f
            index[p].add(wid)
    heap = [(-c, _Rev(p), p) for p, c in stats.items()]
    heapq.heapify(heap)
    merges, mfreqs = [], []
    t0 = time.time()
    while len(merges) < num_merges and heap:
        if deadline and time.time() > deadline:
            break
        negc, _, best = heapq.heappop(heap)
        cur = stats.get(best, 0)
        if cur != -negc:
            if cur > 0:
                heapq.heappush(heap, (-cur, _Rev(best), best))
            continue
        if cur < min_freq:
            break
        touched, changed = 0, set()
        for wid in index.pop(best):
            old = words[wid]
            new = merge_seq(old, best)
            if new == old:  # stale index entry
                continue
            touched += 1
            f = freqs[wid]
            for p in zip(old, old[1:]):
                stats[p] -= f
                changed.add(p)
            for p in zip(new, new[1:]):
                stats[p] += f
                index[p].add(wid)
                changed.add(p)
            words[wid] = new
        for p in changed:
            c = stats[p]
            if c > 0:
                if p != best:
                    heapq.heappush(heap, (-c, _Rev(p), p))
            else:
                del stats[p]
        merges.append(best)
        mfreqs.append(cur)
        if callback:
            callback(len(merges), best, cur, touched, len(heap), time.time() - t0)
    return merges, mfreqs


# --------------------------------------------------------------- applying
class BPE:
    def __init__(self, merges, eow="separate"):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.eow = eow
        self._cache = {}

    def encode_word(self, word, num_merges=None):
        """Apply merges in learned order. Equivalent to running merge_vocab for
        every learned pair in sequence, but only looks at pairs present."""
        limit = len(self.merges) if num_merges is None else num_merges
        key = (word, limit)
        if key in self._cache:
            return self._cache[key]
        sym = init_symbols(word, self.eow)
        last = -1
        while len(sym) > 1:
            best_r, best_p = None, None
            for p in zip(sym, sym[1:]):
                r = self.rank.get(p)
                if r is not None and last < r < limit and (best_r is None or r < best_r):
                    best_r, best_p = r, p
            if best_p is None:
                break
            sym = merge_seq(sym, best_p)
            last = best_r
        self._cache[key] = sym
        return sym

    def encode(self, tokens, num_merges=None):
        out = []
        for w in tokens:
            out.extend(self.encode_word(w, num_merges))
        return out

    def decode(self, symbols):
        """Inverse of encode: marker closes a word. Returns the word list."""
        # a symbol that ends with the marker closes the word. In "separate"
        # mode the marker can be merged into a symbol ('est</w>'), so checking
        # for the bare marker symbol is NOT enough (JOURNAL entry 5).
        words, cur = [], []
        for s in symbols:
            if s.endswith(EOW):
                cur.append(s[: -len(EOW)])
                words.append("".join(cur))
                cur = []
            else:
                cur.append(s)
        assert not cur, "dangling symbols without end-of-word marker"
        return words

    def vocab(self, base_chars, num_merges=None):
        """Symbol vocabulary = initial symbols + merged symbols (paper: size =
        initial vocab + number of merges)."""
        n = len(self.merges) if num_merges is None else num_merges
        v = set(base_chars)
        if self.eow == "separate":
            v.add(EOW)
        else:
            v |= {c + EOW for c in base_chars}
        v |= {a + b for a, b in self.merges[:n]}
        return v


def save_merges(merges, path, eow="separate"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"#version: bpe-{eow}\n")
        for a, b in merges:
            f.write(f"{a} {b}\n")
