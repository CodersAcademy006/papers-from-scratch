test error %, mean of last 3 epochs, mean +- sample std over 3 seeds | train NLL after epoch 1 | train NLL last epoch
| bz | method | test err % | NLL ep1 | NLL last |
|---|---|---|---|---|
| 128 | none | 2.58 +- 0.06 | 0.9184 | 0.0587 |
| 128 | batchnorm | 1.54 +- 0.03 | 0.1689 | 0.0033 |
| 128 | layernorm | 1.87 +- 0.22 | 0.4138 | 0.0065 |
| 16 | none | 1.81 +- 0.25 | 0.3060 | 0.0054 |
| 16 | batchnorm | 1.65 +- 0.05 | 0.3119 | 0.0317 |
| 16 | layernorm | 1.91 +- 0.09 | 0.2603 | 0.0122 |
| 4 | none | 2.44 +- 0.10 | 0.2546 | 0.0307 |
| 4 | batchnorm | 4.66 +- 0.84 | 0.6985 | 0.2549 |
| 4 | layernorm | 1.93 +- 0.25 | 0.2522 | 0.0135 |

check 1: BN - LN at bz4 per seed [2.34, 1.89, 3.95], mean 2.73 (need >= 0.5, all > 0): PASS
check 2: err(bz4) - err(bz128), LN +0.06, BN +3.12 (need LN < BN): PASS
check 3: NLL after epoch 1 at bz4, LN [0.258, 0.248, 0.251] BN [0.699, 0.702, 0.694] (need LN < BN every seed): PASS
