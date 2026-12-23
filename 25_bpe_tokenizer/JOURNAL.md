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

## Entry 6 — Full run (Kaggle CPU, 12-23, bpe25-run v1)

Whole pipeline took 182 s of compute; every stage passed on the first launch (smoke, 11/11 tests, both
full subword-nmt compares, full experiments). Raw log: `logs/kaggle_stdout.log`, numbers: `logs/results.json`,
wandb runs (8, four smoke + four full, ~50 keys each in `eval`) synced to project papers-from-scratch.

**Matches subword-nmt at scale.** 200k lines, 10k merges, fused eow: de and en both give 10000 identical merges,
0 segmentation disagreements on the held-out unique words (de 13,994 words, en 8,811). Mine took 38.8 s vs
33.6 s (de) and 8.3 s vs 13.4 s (en), so the heap learner is not slower than the reference. On the
3000-word / 200-merge bench the naive Algorithm 1 takes 1.93 s and the incremental one 0.254 s (7.6x).

**Europarl, 200k lines each side.** de: 5.33M tokens, 104k types; en: 5.69M tokens, 39k types.

| merges | de tokens/word | de word-OOV | en tokens/word | en word-OOV |
|---|---|---|---|---|
| 500 | 2.43 | 30.2% | 2.00 | 23.9% |
| 2000 | 1.71 | 18.2% | 1.42 | 11.4% |
| 8000 | 1.26 | 8.1% | 1.10 | 2.8% |
| 20000 | 1.11 | 4.1% | 1.03 | 0.9% |

"word-OOV" is the share of held-out word tokens missing from a word-level vocab of the V most frequent training words (V = nominal BPE vocab size). German needs about 2.5x the merges English needs for the same OOV, which is the compounding story from
the paper (Einfuhrsteuern -> `Einfuhr ste uern`). Only 1.1e-5 of held-out characters are unknown to BPE at
all, so open vocabulary holds. 1.3% of German held-out words are unseen in training and a single word
costs about 3-9 pieces depending on k.

**Joint vs separate (k = 20000).** Of 7003 words that occur in both languages, the same word gets the same
segmentation in 25.5% of cases with separate models and 100% with the joint model, which is the paper's
reason for joint BPE (consistent names and cognates). The joint union vocab is 19,814 vs 35,746 for the
two separate ones. The price: German tokens/word is higher (1.17 vs 1.11 at k = 20000) because
merges are shared with English, and the singleton-symbol fraction goes up (5.4% vs 1.2% in de).

**Not done / what could improve.** No translation model, so the paper's BLEU and rare-word F1 are not
reproduced, only segmentation-level claims. Europarl is not WMT15, so absolute numbers differ. Ties use
max (freq, pair), not first-in-dict-order (entry 4). No min-frequency pruning, no byte-level variant.
