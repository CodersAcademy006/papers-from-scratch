| arm | RF (samples / ms) | layers | params | seeds | steps | held-out bits (t>=1023) mean [min,max] | bits all positions | next-sample acc |
|---|---|---|---|---|---|---|---|---|
| dilated2 | 1024 / 128 | 18 | 169088 | 2 | 20000 | 4.574 [4.569, 4.578] | 4.913 | 0.150 |
| dilated1 | 513 / 64 | 9 | 103136 | 2 | 20000 | 4.616 [4.616, 4.616] | 4.957 | 0.147 |
| undilated | 20 / 2 | 18 | 169088 | 2 | 20000 | 4.675 [4.672, 4.677] | 5.025 | 0.144 |

baselines on the same held-out samples: uniform 8.000, unigram 7.394, order-1 count model 5.621 bits/sample.
