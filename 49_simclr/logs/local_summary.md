| config | head | tau | aug | steps | probe h (mean +- std) | probe z | seeds |
|---|---|---|---|---|---|---|---|
| random | none | 0.5 | None | 0 | 0.3500 +- 0.0000 | - | 1 |
| base | mlp | 0.5 | crop_color | 150 | 0.4254 +- 0.0000 | 0.3958 | 1 |
| tau0.1 | mlp | 0.1 | crop_color | 150 | 0.4150 +- 0.0000 | 0.4098 | 1 |
| tau1.0 | mlp | 1.0 | crop_color | 150 | 0.4162 +- 0.0000 | 0.3792 | 1 |
| nohead | none | 0.5 | crop_color | 150 | 0.4024 +- 0.0000 | - | 1 |
| aug_crop | mlp | 0.5 | crop | 150 | 0.3890 +- 0.0000 | 0.3304 | 1 |
| aug_color | mlp | 0.5 | color | 150 | 0.3798 +- 0.0000 | 0.3478 | 1 |
