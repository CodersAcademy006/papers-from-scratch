| env | arm | seeds | eval mean per seed (greedy, 50 eps) | mean | train return last 5 iters | max clipfrac | mean KL after update |
|---|---|---|---|---|---|---|---|
| cartpole | clip0.2 | 3 | 500, 500, 500 | 500 | 500 | 0.18 | 0.0043 |
| cartpole | kl | 3 | 500, 500, 500 | 500 | 500 | 0.57 | 0.0212 |
| cartpole | noclip | 3 | 500, 402, 500 | 467 | 481 | 0.71 | 0.7480 |
| pendulum | clip0.2 | 1 | -218 | -218 | -199 | 0.32 | 0.0526 |
