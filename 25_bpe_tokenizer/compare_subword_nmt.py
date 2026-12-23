"""
Compare my learner/encoder with the reference implementation of the same
algorithm, subword-nmt 0.3.8 (the code released with the paper). Reference
only: nothing from it is used by bpe.py.

Run with the interpreter that has subword-nmt installed (bpe.py is stdlib-only):
    <ref venv python> compare_subword_nmt.py LANG N_LINES N_MERGES

subword-nmt uses the 'fused' end-of-word convention (last char = 'r</w>'), so
the exact-equality check uses my eow='fused'. The paper's separate-symbol
variant has no reference implementation here; it is covered by the naive
transcription test instead.
"""
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpe
from data import load
from subword_nmt import apply_bpe as ref_apply, learn_bpe as ref_learn

lang, n_lines, n_merges = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
train, held = load(lang, n_train=n_lines, n_held=5000)
train_tok = [" ".join(bpe.pretokenize(l)) for l in train]

t = time.time()
ref_out = io.StringIO()
# min_frequency=1: the paper has no frequency floor (subword-nmt default is 2)
ref_learn.learn_bpe(io.StringIO("\n".join(train_tok) + "\n"), ref_out, n_merges, min_frequency=1)
t_ref = time.time() - t
ref_lines = ref_out.getvalue().splitlines()[1:]  # drop #version header
ref_merges = [tuple(l.split(" ")) for l in ref_lines]

t = time.time()
mine, _ = bpe.learn_bpe(bpe.count_words(train), n_merges, eow="fused")
t_mine = time.time() - t

n = min(len(mine), len(ref_merges))
first_diff = next((i for i in range(n) if mine[i] != ref_merges[i]), None)
res = {"lang": lang, "lines": n_lines, "merges_requested": n_merges,
       "mine": len(mine), "ref": len(ref_merges), "first_diff": first_diff,
       "secs_mine": round(t_mine, 1), "secs_ref": round(t_ref, 1)}

# segmentation of held-out words
ref_bpe = ref_apply.BPE(io.StringIO("#version: 0.2\n" + "\n".join(" ".join(m) for m in ref_merges) + "\n"))
enc = bpe.BPE(mine, eow="fused")
words = sorted({w for l in held for w in bpe.pretokenize(l)})
dis = []
for w in words:
    r = ref_bpe.segment(w).split(" ")
    r = [s[:-2] if s.endswith("@@") else s + bpe.EOW for s in r]
    m = list(enc.encode_word(w))
    if r != m:
        dis.append((w, r, m))
res.update(heldout_unique_words=len(words), seg_disagreements=len(dis), examples=dis[:10])
print(json.dumps(res, ensure_ascii=False, indent=1))
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
with open(os.path.join(HERE, "logs", f"compare_subword_nmt_{lang}_{n_lines}_{n_merges}.json"), "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
sys.exit(0 if first_diff is None and len(mine) == len(ref_merges) and not dis else 1)
