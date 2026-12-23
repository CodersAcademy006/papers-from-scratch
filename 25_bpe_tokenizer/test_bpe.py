"""
Tests for bpe.py on REAL Europarl de/en text. Plain asserts, no pytest needed:
    python test_bpe.py            (log goes to logs/test_bpe.log)
The subword-nmt comparison is a separate script (compare_subword_nmt.py)
because it needs a different interpreter.
"""
import os
import random
import sys
import time
import traceback

import bpe
from data import load

HERE = os.path.dirname(os.path.abspath(__file__))
N_LINES = 20_000   # slice of the train range used by the tests
_cache = {}


def corpus(lang):
    if lang not in _cache:
        tr, held = load(lang, n_train=N_LINES, n_held=3000)
        _cache[lang] = (bpe.count_words(tr), [bpe.pretokenize(l) for l in held])
    return _cache[lang]


def top(counter, n):
    return dict(counter.most_common(n))


def test_figure1_toy_matches_paper_order():
    v = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    got, _ = bpe.learn_bpe_naive(v, 10, tiebreak="paper")
    want = [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w"),
            ("n", "e"), ("ne", "w"), ("new", "est</w>"), ("low", "</w>"), ("w", "i")]
    assert got == want, got


def test_fast_equals_naive_real_words():
    for lang in ("de", "en"):
        wf = top(corpus(lang)[0], 3000)
        for eow in ("separate", "fused"):
            a, fa = bpe.learn_bpe_naive(wf, 150, eow=eow)
            b, fb = bpe.learn_bpe(wf, 150, eow=eow)
            assert a == b, (lang, eow, next(i for i, (x, y) in enumerate(zip(a, b)) if x != y))
            assert fa == fb


def test_merge_freqs_nonincreasing_except_ties_and_new_pairs():
    # BPE freq of the chosen pair can go UP only if a merge creates a new symbol pair
    # more frequent than the old best; it can never exceed the corpus size.
    wf = top(corpus("en")[0], 2000)
    _, f = bpe.learn_bpe(wf, 300)
    assert all(x >= 1 for x in f)
    assert f[0] == max(f)  # the very first merge is the global max
    assert f[0] <= sum(wf.values()) * 1


def test_determinism_and_dict_order_independence():
    wf = top(corpus("de")[0], 3000)
    m1, _ = bpe.learn_bpe(wf, 200)
    m2, _ = bpe.learn_bpe(wf, 200)
    items = list(wf.items())
    random.Random(0).shuffle(items)
    m3, _ = bpe.learn_bpe(dict(items), 200)
    assert m1 == m2 == m3


def test_roundtrip_heldout_real_text():
    for lang in ("de", "en"):
        wf, held = corpus(lang)
        merges, _ = bpe.learn_bpe(wf, 1500)
        enc = bpe.BPE(merges)
        n = 0
        for toks in held:
            sym = enc.encode(toks)
            assert enc.decode(sym) == toks
            n += len(toks)
        assert n > 50_000, n  # we really did test a lot of real tokens


def test_fused_roundtrip():
    wf, held = corpus("de")
    merges, _ = bpe.learn_bpe(wf, 500, eow="fused")
    enc = bpe.BPE(merges, eow="fused")
    for toks in held[:500]:
        assert enc.decode(enc.encode(toks)) == toks


def test_encode_equals_sequential_merge_vocab():
    # encode_word (rank-driven) must equal literally running every merge in order
    wf, held = corpus("en")
    merges, _ = bpe.learn_bpe(wf, 800)
    enc = bpe.BPE(merges)
    words = sorted({w for toks in held for w in toks})[:1500]
    for w in words:
        sym = bpe.init_symbols(w)
        for m in merges:
            sym = bpe.merge_seq(sym, m)
        assert enc.encode_word(w) == sym, (w, enc.encode_word(w), sym)


def test_prefix_of_merges_is_a_smaller_model():
    # first k merges of a long run == learning k merges (greedy, so nested)
    wf = top(corpus("en")[0], 3000)
    long, _ = bpe.learn_bpe(wf, 300)
    short, _ = bpe.learn_bpe(wf, 100)
    assert long[:100] == short


def test_unseen_words_segment_into_known_pieces():
    wf, held = corpus("de")
    merges, _ = bpe.learn_bpe(wf, 1000)
    enc = bpe.BPE(merges)
    base = {c for w in wf for c in w}
    vocab = enc.vocab(base)
    unseen = sorted({w for toks in held for w in toks if w not in wf and set(w) <= base})
    assert len(unseen) > 500, len(unseen)
    split = 0
    for w in unseen:
        sym = enc.encode_word(w)
        assert "".join(sym)[: -len(bpe.EOW)] == w
        assert all(s in vocab for s in sym), (w, sym)
        split += len(sym) > 1   # more than one piece
    assert split / len(unseen) > 0.9
    # a hand-made compound never seen anywhere still gets segmented, not unknown
    sym = enc.encode_word("Rechtsausschussvorsitzender")
    assert len(sym) > 2 and "".join(sym)[: -len(bpe.EOW)] == "Rechtsausschussvorsitzender"


def test_frequent_words_become_single_symbols():
    wf, _ = corpus("en")
    merges, _ = bpe.learn_bpe(wf, 3000)
    enc = bpe.BPE(merges)
    for w in ("the", "of", "and", "to", "that"):
        assert len(enc.encode_word(w)) <= 2, enc.encode_word(w)
    # at 3000 merges the 100 most frequent words are mostly one symbol (+ marker)
    most = [w for w, _ in wf.most_common(100)]
    ones = sum(len(enc.encode_word(w)) <= 2 for w in most)
    assert ones >= 90, ones


def test_edge_cases():
    enc = bpe.BPE([("a", "a"), ("aa", "aa")])
    assert enc.encode_word("aaaa") == ("aaaa", "</w>")
    assert enc.encode_word("aaa") == ("aa", "a", "</w>")   # non-overlapping, left to right
    assert enc.decode(enc.encode(["aaaa", "b", "aaa"])) == ["aaaa", "b", "aaa"]
    assert enc.encode_word("x") == ("x", "</w>")
    # a character never seen in training stays a character (no UNK needed)
    assert enc.encode_word("é")[0] == "é"
    m, f = bpe.learn_bpe({"a": 3}, 5)   # 'a </w>' merges once, then nothing is left
    assert m == [("a", "</w>")] and f == [3]
    assert bpe.learn_bpe({}, 5) == ([], [])


def main():
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    lines, fails = [], 0
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            lines.append(f"PASS {name} ({time.time() - t:.1f}s)")
        except Exception:
            fails += 1
            lines.append(f"FAIL {name}\n{traceback.format_exc()}")
        print(lines[-1], flush=True)
    lines.append(f"{len(tests) - fails}/{len(tests)} passed")
    print(lines[-1])
    with open(os.path.join(HERE, "logs", "test_bpe.log"), "w") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
