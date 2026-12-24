
**hull** (train n 5-15, fixed-vocab heads have V = 16; exact-match %, token acc % in brackets; `*` = longer than training)

| head | seeds | n=5 | n=10 | n=15 | n=20* | n=30* | n=40* | n=50* |
|---|---|---|---|---|---|---|---|---|
| Ptr-Net (paper) | 1 | 88.0 (94.3) | 82.5 (91.7) | 79.0 (89.9) | 64.5 (84.1) | 46.5 (73.2) | 37.0 (68.8) | 28.0 (63.6) |
| LSTM+attention, fixed vocab | 1 | 87.5 (94.6) | 79.5 (89.8) | 75.0 (88.2) | 2.0 (28.9) | 0.0 (10.6) | 0.0 (7.4) | 0.0 (4.2) |
