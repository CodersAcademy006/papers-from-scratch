
**hull** (train n 5-15, fixed-vocab heads have V = 16; exact-match %, token acc % in brackets; `*` = longer than training)

| head | seeds | n=5 | n=10 | n=15 | n=20* | n=30* | n=40* | n=50* |
|---|---|---|---|---|---|---|---|---|
| Ptr-Net (paper) | 2 | 89.0 (95.2) | 82.5 (91.8) | 77.2 (88.8) | 65.8 (84.9) | 47.2 (73.6) | 36.0 (68.3) | 26.2 (61.9) |
| LSTM+attention, fixed vocab | 2 | 90.0 (95.8) | 79.8 (90.1) | 76.0 (88.6) | 2.2 (29.6) | 0.0 (10.6) | 0.0 (7.0) | 0.0 (3.6) |
| LSTM seq2seq, fixed vocab | 2 | 65.3 (83.5) | 29.5 (67.5) | 5.5 (42.2) | 0.0 (20.7) | 0.0 (8.1) | 0.0 (4.5) | 0.0 (2.7) |

**sort** (train n 5-12, fixed-vocab heads have V = 13; exact-match %, token acc % in brackets; `*` = longer than training)

| head | seeds | n=5 | n=8 | n=12 | n=16* | n=24* | n=32* |
|---|---|---|---|---|---|---|---|
| Ptr-Net (paper) | 2 | 96.5 (99.2) | 93.3 (99.0) | 79.8 (97.8) | 48.3 (94.9) | 0.8 (82.0) | 0.0 (57.8) |
| LSTM+attention, fixed vocab | 2 | 93.8 (98.7) | 84.2 (97.7) | 57.5 (94.9) | 0.0 (33.1) | 0.0 (10.0) | 0.0 (5.2) |
| LSTM seq2seq, fixed vocab | 2 | 88.0 (97.1) | 65.0 (93.1) | 0.2 (62.7) | 0.0 (23.7) | 0.0 (8.7) | 0.0 (5.5) |

**tsp** (train n 5-8, fixed-vocab heads have V = 9; exact-match %, token acc % in brackets; `*` = longer than training)

| head | seeds | n=5 | n=6 | n=7 | n=8 | n=9* | n=10* | TSP length ratio (valid tours) |
|---|---|---|---|---|---|---|---|---|
| Ptr-Net (paper) | 2 | 85.8 (92.4) | 71.0 (86.1) | 60.5 (81.2) | 48.0 (74.2) | 30.5 (65.7) | 17.2 (58.8) | 1.002 / 1.007 / 1.010 / 1.016 / 1.020 / 1.035 |
| LSTM+attention, fixed vocab | 2 | 62.3 (84.3) | 40.2 (75.8) | 22.8 (65.6) | 6.8 (57.0) | 0.0 (41.9) | 0.0 (33.1) | 1.008 / 1.016 / 1.032 / 1.041 / nan / nan |
| LSTM seq2seq, fixed vocab | 2 | 60.5 (83.5) | 36.2 (75.2) | 14.3 (63.7) | 4.2 (54.5) | 0.0 (41.9) | 0.0 (33.2) | 1.010 / 1.019 / 1.044 / 1.070 / nan / nan |
