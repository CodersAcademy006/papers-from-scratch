| model | solver/K | grad method | test acc % (mean +- std, n seeds) | params | ODE/block params | NFE fwd | evals bwd | floats stored/batch | train compute s |
|---|---|---|---|---|---|---|---|---|---|
| resnet6 | euler/6 | resnet | 97.88 +- 0.09 (n=2) | 63562 | 50304 | 6 | 6 | 57344 | 8 |
| rknet_rk4_K2 | rk4/2 | backprop | 97.70 +- 0.03 (n=2) | 21642 | 8384 | 8 | 14 | 24576 | 18 |
| odenet_rk4_K2 | rk4/2 | adjoint | 97.73 +- 0.02 (n=2) | 21642 | 8384 | 8 | 16 | 8192 | 19 |
| rknet_euler_K6 | euler/6 | backprop | 97.75 +- 0.09 (n=2) | 21642 | 8384 | 6 | 6 | 57344 | 10 |
| odenet_euler_K6 | euler/6 | adjoint | 97.71 +- 0.07 (n=2) | 21642 | 8384 | 6 | 12 | 8192 | 15 |
