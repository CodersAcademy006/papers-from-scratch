lr 0.01 sensitivity (not part of the bar): test err %, mean of last 3 epochs, complete runs only
| bz | method | n | test err % | NLL ep1 | NLL last |
|---|---|---|---|---|---|
| 128 | none | 3 | 9.92 +- 0.10 | 2.2844 | 0.3466 |
| 128 | batchnorm | 3 | 1.72 +- 0.07 | 0.3505 | 0.0159 |
| 128 | layernorm | 3 | 1.91 +- 0.01 | 0.3433 | 0.0168 |
| 16 | none | 3 | 2.89 +- 0.04 | 1.0333 | 0.0762 |
| 16 | batchnorm | 3 | 1.62 +- 0.03 | 0.2326 | 0.0232 |
| 16 | layernorm | 3 | 1.67 +- 0.07 | 0.1927 | 0.0037 |
| 4 | none | 2 | 1.87 +- 0.12 | 0.4749 | 0.0124 |
| 4 | batchnorm | 2 | 4.06 +- 0.21 | 0.5474 | 0.1880 |
| 4 | layernorm | 2 | 1.90 +- 0.16 | 0.2072 | 0.0081 |
