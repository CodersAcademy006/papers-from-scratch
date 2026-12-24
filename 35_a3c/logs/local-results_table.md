| env | experiment | arm | runs reaching thr | wall-clock to thr (s) / AUC | env steps to thr | throughput / final50 |
|---|---|---|---|---|---|---|
| cartpole | speedup | a2c w=1 | 3/3 | 3.3 +- 0.4 | 56738 +- 8439 | 17263 |
| cartpole | speedup | a2c w=2 | 3/3 | 1.8 +- 0.3 | 51800 +- 3562 | 28980 |
| cartpole | speedup | a2c w=4 | 3/3 | 1.2 +- 0.1 | 54073 +- 7175 | 45884 |
| cartpole | speedup | a3c w=1 | 3/3 | 3.7 +- 0.5 | 56738 +- 8439 | 15269 |
| cartpole | speedup | a3c w=2 | 3/3 | 2.2 +- 0.2 | 57693 +- 4485 | 26482 |
| cartpole | speedup | a3c w=4 | 3/3 | 1.6 +- 0.1 | 60172 +- 1337 | 36627 |
| cartpole | ablation nstep | n=1 | 3/3 | AUC 328.2 +- 34.5 | steps-to-thr 21948 | final50 453.9 +- 58.7 |
| cartpole | ablation nstep | n=5 | 3/3 | AUC 197.0 +- 4.6 | steps-to-thr 55040 | final50 277.3 +- 28.2 |
| cartpole | ablation nstep | n=20 | 3/3 | AUC 155.6 +- 7.2 | steps-to-thr 94700 | final50 218.3 +- 21.7 |
| cartpole | ablation entropy | b=0.0 | 3/3 | AUC 214.9 +- 22.6 | steps-to-thr 56163 | final50 298.9 +- 68.4 |
| cartpole | ablation entropy | b=0.01 | 3/3 | AUC 197.0 +- 4.6 | steps-to-thr 55040 | final50 277.3 +- 28.2 |
| cartpole | ablation entropy | b=0.05 | 3/3 | AUC 188.1 +- 6.0 | steps-to-thr 58773 | final50 241.9 +- 14.7 |
