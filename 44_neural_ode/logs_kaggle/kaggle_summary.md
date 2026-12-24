| model | solver/K | grad method | test acc % (mean +- std, n seeds) | params | ODE/block params | NFE fwd | evals bwd | floats stored/batch | train compute s |
|---|---|---|---|---|---|---|---|---|---|
| resnet6 | euler/6 | resnet | 97.85 +- 0.21 (n=5) | 63562 | 50304 | 6 | 6 | 57344 | 196 |
| rknet_rk4_K2 | rk4/2 | backprop | 97.91 +- 0.07 (n=4) | 21642 | 8384 | 8 | 14 | 24576 | 378 |
| odenet_rk4_K2 | rk4/2 | adjoint | 97.82 +- 0.11 (n=4) | 21642 | 8384 | 8 | 16 | 8192 | 419 |
| rknet_euler_K6 | euler/6 | backprop | 97.89 +- 0.07 (n=4) | 21642 | 8384 | 6 | 6 | 57344 | 220 |
| odenet_euler_K6 | euler/6 | adjoint | 97.76 +- 0.09 (n=4) | 21642 | 8384 | 6 | 12 | 8192 | 320 |
