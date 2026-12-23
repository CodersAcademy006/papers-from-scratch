"""Test-set BLEU (2000 held-out pairs, greedy) for the trained GRU encoder-decoder."""
import sys, json, numpy as np
sys.argv = ["train.py", "--epochs", "0", "--out", "logs"]
exec(open("train.py").read().split("p = init(")[0])  # reuse data loading, batch, bleu, translate
p = dict(np.load("logs/params.npz")); test = load("test")
h = translate(p, test); b = bleu([e for _, e in test], h)
json.dump(dict(test_bleu=b, n=len(test)), open("logs/test_bleu.json", "w")); print("test BLEU", b)
