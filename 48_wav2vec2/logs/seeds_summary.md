| encoder, probe or fine-tune | n=2 | n=5 | n=10 | n=25 |
|---|---|---|---|---|
| random + probe | 0.139 +- 0.000 | 0.147 +- 0.000 | 0.154 +- 0.000 | 0.171 +- 0.000 |
| main pretrained + probe | 0.187 +- 0.008 | 0.238 +- 0.005 | 0.269 +- 0.017 | 0.311 +- 0.004 |
| nodiv pretrained + probe | 0.182 +- 0.003 | 0.228 +- 0.008 | 0.270 +- 0.011 | 0.314 +- 0.004 |
| scratch, trained on labels | 0.150 +- 0.000 | 0.168 +- 0.000 | 0.197 +- 0.000 | 0.219 +- 0.000 |
| main pretrained, fine-tuned | 0.167 +- 0.007 | 0.196 +- 0.013 | 0.240 +- 0.011 | 0.246 +- 0.005 |

Each cell: mean over 3 label seeds, then mean +- sample std over 3 pretraining seeds (random and scratch do not depend on the pretraining seed).
Bar 1 (main minus random probe, n=25, >= 0.05 in every seed): [0.144, 0.14, 0.136] -> met
Bar 2 (main minus nodiv probe, n=25, mean >= +0.02): per seed [-0.001, -0.006, -0.002], mean -0.003 -> MISSED
