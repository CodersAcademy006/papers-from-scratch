| arm | RF (samples / ms) | layers | params | seeds | steps | held-out bits (t>=1023) mean [min,max] | bits all positions | next-sample acc |
|---|---|---|---|---|---|---|---|---|
| dilated2 | 1024 / 128 | 18 | 169088 | 2 | 1000 | 5.228 [5.212, 5.244] | 5.287 | 0.092 |
| dilated1 | 513 / 64 | 9 | 103136 | 2 | 1000 | 5.343 [5.335, 5.350] | 5.408 | 0.091 |
| undilated | 20 / 2 | 18 | 169088 | 2 | 1000 | 5.131 [5.123, 5.139] | 5.205 | 0.094 |

baselines on the same held-out samples: uniform 8.000, unigram 7.189, order-1 count model 5.458 bits/sample.
