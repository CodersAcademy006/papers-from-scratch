| arm | trainable params | % of full | shifted test acc (mean +- std) | orig-task acc after adapt | merge max logit diff | infer ms unmerged / merged |
|---|---|---|---|---|---|---|
| full (lr 0.003) | 269322 | 100.0 | 0.6410 +- 0.0000 | 0.5800 | - | - |
| last (lr 0.003) | 2570 | 1.0 | 0.1290 +- 0.0000 | 0.7130 | - | - |
| lora_r1 (lr 0.003) | 1818 | 0.7 | 0.1710 +- 0.0000 | 0.7380 | 1.2e-14 | 22.38 / 16.57 |
| lora_r2 (lr 0.003) | 3636 | 1.4 | 0.1810 +- 0.0000 | 0.8250 | 1.6e-14 | 31.03 / 31.10 |
| lora_r4 (lr 0.003) | 7272 | 2.7 | 0.1520 +- 0.0000 | 0.7650 | 1.5e-14 | 50.49 / 38.15 |
| lora_r8 (lr 0.003) | 14544 | 5.4 | 0.1260 +- 0.0000 | 0.7590 | 1.5e-14 | 41.39 / 20.96 |

pretrained zero-shot on rotated test: 0.0970; pretrained on original test: 0.8760

Ablation (r=4):

| arm | init val acc (epoch 0) | init orig-task acc | final shifted test acc |
|---|---|---|---|
| lora_r4 | 0.0760 | 0.8760 | 0.1520 |
| lora_r4_alpha4 | 0.0760 | 0.8760 | 0.1470 |
| lora_r4_alpha64 | 0.0760 | 0.8760 | 0.3530 |
| lora_r4_Binit0.1 | 0.1000 | 0.7570 | 0.2400 |

Adaptation-set size sweep (shifted test acc):

| N | full | last | lora_r1 | lora_r4 | lora_r8 |
|---|---|---|---|---|---|
| 100 | 0.4240 | 0.1300 | 0.1420 | 0.1360 | 0.1360 |
| 200 | 0.6410 | 0.1290 | 0.1710 | 0.1520 | 0.1260 |

lr sweep (val acc, seed 0):

- full: {'0.003': 0.754}
- last: {'0.003': 0.09}
- lora_r1: {'0.003': 0.156}
- lora_r2: {'0.003': 0.172}
- lora_r4: {'0.003': 0.15}
- lora_r8: {'0.003': 0.11}