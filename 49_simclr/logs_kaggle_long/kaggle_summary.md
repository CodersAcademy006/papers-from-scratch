| config | head | tau | aug | steps | probe h (mean +- std) | probe z | seeds |
|---|---|---|---|---|---|---|---|
| random | none | 0.5 | None | 0 | 0.3650 +- 0.0075 | - | 2 |
| base | mlp | 0.5 | crop_color | 1200 | 0.4998 +- 0.0053 | 0.4682 | 2 |
| tau0.1 | mlp | 0.1 | crop_color | 1200 | 0.5262 +- 0.0010 | 0.5074 | 2 |
| tau1.0 | mlp | 1.0 | crop_color | 1200 | 0.4958 +- 0.0030 | 0.4535 | 2 |
| nohead | none | 0.5 | crop_color | 1200 | 0.4596 +- 0.0055 | - | 2 |
| aug_crop | mlp | 0.5 | crop | 1200 | 0.4205 +- 0.0008 | 0.3590 | 2 |
| aug_color | mlp | 0.5 | color | 1200 | 0.3629 +- 0.0008 | 0.3015 | 2 |
