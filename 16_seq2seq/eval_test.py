"""Test BLEU for a trained run: greedy on all 2000 test pairs, beam (k=5) on the first 500. usage: eval_test.py forward|reversed"""
import sys, json, numpy as np
tag = sys.argv[1]
sys.argv = ["train.py", "--epochs", "0", "--out", "logs", "--L", "2"] + (["--reverse"] if tag == "reversed" else [])
exec(open("train.py").read().split("p = init(")[0])  # reuse data loading, batch, bleu, greedy decode
p = dict(np.load(f"logs/params_{tag}.npz")); test = load("test")
g = bleu([e for _, e in test], translate(p, test))
sub = test[:500]; hb = []
for pr in sub:
    src, sm, *_ = batch([pr]); hb.append([vocab["tgt"][j] for j in beam(p, src, sm, a.L, k=5)])
bg = bleu([e for _, e in sub], translate(p, sub)); bb = bleu([e for _, e in sub], hb)
r = dict(tag=tag, greedy_2000=g, greedy_500=bg, beam5_500=bb); json.dump(r, open(f"logs/test_bleu_{tag}.json", "w")); print(r)
