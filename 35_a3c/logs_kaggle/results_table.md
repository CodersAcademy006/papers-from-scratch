| env | experiment | arm | runs reaching thr | wall-clock to thr (s) / AUC | env steps to thr | throughput / final50 |
|---|---|---|---|---|---|---|
| cartpole | speedup | a2c w=1 | 5/5 | 10.6 +- 1.9 | 51128 +- 8950 | 4845 |
| cartpole | speedup | a2c w=2 | 5/5 | 6.5 +- 0.9 | 50658 +- 6683 | 7820 |
| cartpole | speedup | a2c w=4 | 5/5 | 4.9 +- 0.4 | 57020 +- 5408 | 11725 |
| cartpole | speedup | a3c w=1 | 5/5 | 10.5 +- 1.8 | 51128 +- 8950 | 4860 |
| cartpole | speedup | a3c w=2 | 5/5 | 6.8 +- 0.7 | 60933 +- 7162 | 8837 |
| cartpole | speedup | a3c w=4 | 5/5 | 4.6 +- 0.9 | 47372 +- 10383 | 10158 |
| cartpole | ablation nstep | n=1 | 5/5 | AUC 335.9 +- 47.7 | steps-to-thr 24497 | final50 450.2 +- 74.2 |
| cartpole | ablation nstep | n=5 | 5/5 | AUC 201.1 +- 8.2 | steps-to-thr 52507 | final50 260.7 +- 23.9 |
| cartpole | ablation nstep | n=20 | 5/5 | AUC 149.1 +- 9.1 | steps-to-thr 104904 | final50 220.9 +- 23.8 |
| cartpole | ablation entropy | b=0.0 | 5/5 | AUC 220.4 +- 65.3 | steps-to-thr 50049 | final50 310.7 +- 95.1 |
| cartpole | ablation entropy | b=0.01 | 5/5 | AUC 201.1 +- 8.2 | steps-to-thr 52507 | final50 260.7 +- 23.9 |
| cartpole | ablation entropy | b=0.05 | 5/5 | AUC 192.6 +- 5.0 | steps-to-thr 60142 | final50 271.9 +- 15.2 |
| acrobot | speedup | a2c w=1 | 0/2 | nan +- nan | nan +- nan | 3260 |
| acrobot | speedup | a2c w=2 | 0/2 | nan +- nan | nan +- nan | 4464 |
| acrobot | speedup | a2c w=4 | 0/2 | nan +- nan | nan +- nan | 5683 |
| acrobot | speedup | a3c w=1 | 0/2 | nan +- nan | nan +- nan | 3293 |
| acrobot | speedup | a3c w=2 | 0/2 | nan +- nan | nan +- nan | 6104 |
| acrobot | speedup | a3c w=4 | 0/2 | nan +- nan | nan +- nan | 6939 |
| acrobot | ablation nstep | n=1 | 0/2 | AUC -497.2 +- 0.5 | steps-to-thr n/a | final50 -498.5 +- 0.0 |
| acrobot | ablation nstep | n=5 | 0/2 | AUC -497.9 +- 0.3 | steps-to-thr n/a | final50 -495.9 +- 0.7 |
| acrobot | ablation nstep | n=20 | 1/2 | AUC -371.1 +- 126.8 | steps-to-thr 382440 | final50 -294.7 +- 205.3 |
| acrobot | ablation entropy | b=0.0 | 0/2 | AUC -499.9 +- 0.1 | steps-to-thr n/a | final50 -500.0 +- 0.0 |
| acrobot | ablation entropy | b=0.01 | 0/2 | AUC -497.9 +- 0.3 | steps-to-thr n/a | final50 -495.9 +- 0.7 |
| acrobot | ablation entropy | b=0.05 | 0/2 | AUC -498.5 +- 0.1 | steps-to-thr n/a | final50 -499.2 +- 0.6 |
