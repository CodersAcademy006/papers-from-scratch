| config | head | tau | aug | steps | probe h (mean +- std) | probe z | seeds |
|---|---|---|---|---|---|---|---|
| random | none | 0.5 | None | 0 | 0.3650 +- 0.0075 | - | 2 |
| base | mlp | 0.5 | crop_color | 406 | 0.4772 +- 0.0060 | 0.4453 | 2 |
| tau0.1 | mlp | 0.1 | crop_color | 409 | 0.4961 +- 0.0071 | 0.4800 | 2 |
| tau1.0 | mlp | 1.0 | crop_color | 409 | 0.4728 +- 0.0013 | 0.4314 | 2 |
| nohead | none | 0.5 | crop_color | 415 | 0.4517 +- 0.0019 | - | 2 |
| aug_crop | mlp | 0.5 | crop | 442 | 0.4194 +- 0.0008 | 0.3530 | 2 |
| aug_color | mlp | 0.5 | color | 457 | 0.3663 +- 0.0010 | 0.3043 | 2 |
