# 25 — Neural Machine Translation of Rare Words with Subword Units (BPE)

Sennrich, Haddow, Birch. ACL 2016. arXiv:[1508.07909](https://arxiv.org/abs/1508.07909).
Issue: #20 (decisions are commented there as they were taken).

Category F (tokenization). Pure Python, stdlib only for the implementation (`bpe.py`);
numpy/matplotlib only in the experiment script for figures.

---

## Entry 1 — Sourcing and first read

`paper.pdf` is a local reading aid (gitignored, never committed), read with `pdftotext`.
What the paper claims that is testable without an NMT system: Section 3.2 -- an
aggressive subword segmentation learned by repeated pair merges gives an open
vocabulary with a compact, tunable symbol inventory ("the final symbol vocabulary size
is equal to the size of the initial vocabulary, plus the number of merge operations --
the latter is the only hyperparameter"), and joint BPE (learned on the union of source
and target vocabularies) improves segmentation consistency between languages at the
price of a larger text.

Not reproducible here and not faked: the BLEU / unigram-F1 numbers (Tables 1-3) need
WMT15 en-de/en-ru training of an attention NMT model (Groundhog), weeks of GPU. This
folder reproduces the algorithm and the *statistics of the segmentation* only: sequence
length, compression, OOV rate, vocabulary, consistency.

## Entry 2 — Algorithm 1, transcribed

```
vocab = {word as 'c h a r s </w>' : freq}
repeat num_merges times:
    pairs = get_stats(vocab)        # count adjacent symbol pairs, weighted by word freq
    best  = max(pairs, key=pairs.get)
    vocab = merge_vocab(best, vocab) # regex (?<!\S)A B(?!\S) -> AB on every word
    emit best
```

Details taken from the text: initial vocabulary is the characters plus the end-of-word
symbol `·` (`</w>`, "allows us to restore the original tokenization after
translation"); pairs never cross word boundaries so the algorithm runs on a
frequency-weighted word dictionary; merge list order is the model. `bpe.learn_bpe_naive`
is that code with the same function names. `BPE.encode_word` applies a learned list to a
new word.

Things the pseudocode leaves open, decided in `bpe.py`:
- **Overlapping pairs.** For `a a a` and pair `(a, a)` the count is 2 (overlapping
  counted) but the regex merges once, left to right: `aa a`. The fast learner uses the
  same non-overlapping left-to-right rewrite so the two agree.
- **Pre-tokenization.** Paper used Moses tokenization. Here `re \w+|[^\w\s]` (words and
  single punctuation marks, case kept). Round trip is therefore at the token-sequence
  level, not byte-exact whitespace.
- **Tie-breaking** (entry 4).

## Entry 3 — Data

Europarl v8 de-en, OPUS moses release (`object.pouta.csc.fi/OPUS-Europarl/v8/moses/de-en.txt.zip`,
211 MB zip, 1.92M aligned lines, extracted de 336 MB, en 294 MB). Licence: same as the
original sources (European Parliament proceedings; Koehn 2005, free for research; see
the OPUS README: "the data set comes with the same license as the original sources").
Measured first: first 400,000 lines are 68.9 MB (de, 9.38M whitespace words) and 60.9 MB
(en, 10.19M words), line counts equal (aligned). Only that slice is used (kept in
gitignored `data/`).

Split: lines 0-199,999 = training; lines 300,000-309,999 = held out, a later stretch of
the proceedings (different debates, so unseen words are really unseen). Same split for
de and en (aligned lines).

## Entry 4 — Design decisions and alternatives

**Pair counting data structure.** Complexity per merge, W = number of distinct words,
L = average word length:
- Algorithm 1 as printed: `get_stats` rescans every word, `merge_vocab` regex-substitutes
  every word: O(W L) per merge, O(M W L) total.
- Implemented (`learn_bpe`): `pair -> count` dict, `pair -> {word ids}` inverted index, a
  max-heap with lazy deletion. A merge only rewrites words in the index entry of the
  chosen pair, subtracting old and adding new pair counts. Per merge cost is
  O(freq-of-pair-in-types * L + log heap); the paper itself says "we increase
  efficiency by indexing all pairs, and updating data structures incrementally".
- Alternative not taken: re-sorting stats every merge, or a bucket queue by count. A heap
  with lazy deletion is the smallest thing that works (counts of old pairs only fall; new
  pairs are pushed when they appear; a popped entry whose count is stale is re-pushed
  with the current count).
- Stale index entries (a word that no longer contains the pair) are tolerated and
  skipped by comparing the rewritten word with the old one.

**Tie-breaking changes the merges, even on the paper's own toy example.** Running the
code of Fig. 1 with first-max-in-dict-order gives `es, est, est</w>, lo, low, ne, new,
newest</w>, low</w>, wi`. Taking max over `(freq, pair)` instead gives
`t</w>, st</w>, est</w>, ow, low, west</w>, ne, newest..` because `(e,s)`, `(s,t)`,
`(t,</w>)` all have count 9 and a different one is chosen first. First-max order depends on
dict insertion order, which an incremental learner cannot reproduce cheaply, so both of my learners
use max `(freq, pair)` (same rule as subword-nmt). `learn_bpe_naive(tiebreak="paper")`
keeps the verbatim rule and a test pins it to the Fig. 1 order.

**End-of-word.** Paper: separate symbol `</w>` (it can be merged: `r </w>`). subword-nmt:
the final character carries it (`r</w>`), which skips the first merges of every word.
`eow="separate"` is the paper and the default; `eow="fused"` exists only to compare
against subword-nmt exactly.

**Applying merges.** `encode_word` repeatedly picks the lowest-ranked present pair
greater than the last applied rank and rewrites it everywhere; this is exactly
"replay all merges in order" (tested against the literal replay) but only looks at
pairs actually present. Per-word cache.

**Alternatives skipped:** byte-level BPE (GPT-2) and merge-frequency pruning (`min_frequency`,
subword-nmt default 2) -- the paper has neither. `min_freq=1` everywhere.

## Entry 5 — Real failures

1. **`decode` was wrong for the paper's own end-of-word convention.** First version only
   closed a word on the bare symbol `</w>`. But in the separate convention `</w>` itself
   merges (`est</w>`, `ne`+`west</w>`), so most words end in a merged symbol and
   round-trip hit `AssertionError: dangling symbols without end-of-word marker`.
   Root cause: I assumed the marker stays a separate symbol. Fix: a symbol that ends with
   `</w>` closes the word. The same wrong assumption sat in the unseen-word test, which
   failed for the same reason (2 of 11 tests failed on the first run; 11/11 after).
2. Everything else passed on first run: fast learner == naive Algorithm 1 on 3000
   real words x 150 merges for both languages and both eow modes; shuffled dict order
   gives identical merges; subword-nmt comparison (entry 6) matched on the first run.
