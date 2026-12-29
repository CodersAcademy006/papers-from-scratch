| Citeseer, seeds 100-109 | test % mean | std | min | max | val % | epochs-cap hits | attn entropy layer 1 |
|---|---|---|---|---|---|---|---|
| citeseer_gat | 71.65 | 0.56 | 70.9 | 72.6 | 73.50 | 0 | 1.0000 |
| citeseer_featdrop | 72.98 | 0.62 | 72.2 | 74.0 | 74.14 | 3 | 1.0000 |

Paired difference (featdrop - baseline): +1.33 points, sample std 0.99, paired t = 4.24 (df 9), positive in 9 of 10 seeds.
Bar (featdrop mean >= 71.8): 72.98 -> met. Paper: 72.5 +- 0.7. std in the table is the population std, as in the earlier tables.
