| variant | seeds | steps | FD (lower better) | FD psi=0.7 | PPL | class entropy (max 2.303) | mix coarse: digit==B | mix middle: ==B | mix fine: ==B |
|---|---|---|---|---|---|---|---|---|---|
| nomap | 3 | 2000 | 12.3 +- 2.6 | 25.6 +- 3.4 | 984.8 +- 63.9 | 2.228 +- 0.020 | 0.22 | 0.23 | 0.06 |
| map | 3 | 2000 | 20.3 +- 1.6 | 32.3 +- 5.0 | 1561.2 +- 123.3 | 2.206 +- 0.011 | 0.31 | 0.12 | 0.04 |
| map_mix | 3 | 2000 | 145.8 +- 146.5 | 156.4 +- 144.2 | 1120.3 +- 786.6 | 1.399 +- 0.989 | nan | nan | nan |

FD floor (real train vs real test, 2000 each): 9.24