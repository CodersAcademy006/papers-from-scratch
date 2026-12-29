# Audit, papers 01-10 (read-only; nothing run or trained)

Grade: REPRODUCED = central claim shown with evidence at a stated scale; PARTIAL = part of it shown; FAILED = not shown (code may still be correct).
Hours are rough estimates, not measured. They scale from the Mac timings in the logs where logged; T4 figures assume a float32 CuPy port (not written; no CuPy in the repo).

| # | paper | grade | headline matches committed log? | code gaps (per report/journal) | smallest run to raise grade | est. hours, hardware |
|---|---|---|---|---|---|---|
| 01 | backprop 1986 | REPRODUCED (symmetry experiment only) | yes: 25/100 in `logs/seed_sweep.log` | family tree; recurrent equivalence; no autograd engine despite folder name | family-tree task + commit the 5k/14.25k-sweep rerun and gradcheck log | <0.5, Kaggle CPU (or local) |
| 02 | dropout | PARTIAL | yes: 10.32 / 8.68 % in `logs/run_nodropout.log`, `run_dropout.log` | conv nets, other datasets; paper-scale MNIST (2k images, 300 ep, 784-256-128-10, eps0 1.0 not 10) | 784-800-800-10, 60k, both arms, 3000 ep (or 1000, disclosed), 3 seeds | 3-10, T4 |
| 03 | batchnorm | REPRODUCED (Sec 4.1 MNIST only, 1 seed) | yes: 97.57 / 96.62 / 10.32 / 96.98 % in the four `logs/run_*.log` | ImageNet Sec 4.2; inference stats are EMA, not the paper's average | 5 seeds x 4 arms | ~1, Kaggle CPU |
| 04 | Adam | FAILED (Adam loses to AdaGrad; momentum baseline never trains) | yes: 0.0220 / 0.0128 / 2.55 in `logs/run_{adam,adagrad,momentum}.log` | Nesterov, dropout variant, logistic regression, CNN, VAE, AdaMax; summed not mean gradient | mean gradient, Nesterov, small lr grid per optimizer, 3 seeds, 50+ ep, test error | ~2, T4 |
| 05 | layernorm | PARTIAL (weak: 1 seed, unnormalised net best at bz4) | yes: 4.83 / 6.66 / 4.62 / 5.18 / 6.34 % in six `logs/run_*_bz*.log` | all RNN experiments (the paper's main claim), ConvNet; summed gradient confounds batch size | (a) mean-gradient rerun, 60k, 3-5 seeds; (b) small GRU/LSTM with vs without LN, needed for REPRODUCED | (a) 3-6 CPU; (b) 3-4 T4 |
| 06 | LeNet-5 | PARTIAL (borderline: 1.17 % vs 0.95 %, full data) | yes: 0.011700 in `logs/run_lenet5.log` | RBF output, SDLM, distortions, Sec IV+ | 60k clean + distorted, 3-5 seeds; optionally RBF + SDLM | 3-5, T4 (CPU ~3 h per distorted seed) |
| 07 | AlexNet | FAILED (trains to 44.14 %; no paper claim tested) | yes: 0.441400 in `logs/run_alexnet.log` | ImageNet, 2-GPU, augmentation, test-time crops, all ablations; He init replaces paper init | the paper's own Fig. 1 is on CIFAR-10: ReLU vs tanh to 25 % train error; add LRN and overlap-pool ablations, 2-3 seeds | 2-4, T4 (CPU infeasible: ~25 min/epoch on M5) |
| 08 | VGG | FAILED (85.70 % error, near chance) | yes: 0.857000 in `logs/run_vgg.log` | configs B-E, multi-scale, dense eval; 5k images, 160 steps | configs A, B, D at CIFAR scale on 50k (depth claim), smaller FC disclosed | 4-8, T4 |
| 09 | ResNet | FAILED (no plain net, no depth sweep) | yes: 56.13 % final, 55.42 % best in `logs/run_resnet.log` | plain baseline, n=5/7/9+, options B/C; 320 of 64k iterations | plain-20/56 and ResNet-20/56, 50k, paper schedule, checkpointed | 8-12, T4 (short 20k-iter version ~4) |
| 10 | U-Net | PARTIAL (weak: 0.859 pixel acc vs ~0.78 majority) | yes: mean of last 6 val_acc in `logs/training_log.json` = 0.859 (0.78 baseline is journal-only) | overlap-tile, Rand/warping/pixel metrics, dropout, full depth/width, cell-tracking sets | depth 4, fixed val set, Rand + pixel error, ablate weight map and elastic, fix LR decay | 3-5, T4 |

## Notes
- INFEASIBLE on free Kaggle: ImageNet claims of 03 (Sec 4.2), 07 and 08 (1.2M images, days to weeks per model, hand-written CuPy stack); official ISBI-2012 test scores for 10 need the challenge server (test labels not public, from my background knowledge), so use a held-out split. ResNet-110/1202 is impractical within 12 h sessions. The runs above are the scaled substitutes.
- All ten headline numbers match a committed log. Many secondary claims do not: gradcheck output has no committed log in 01-10, and several reports quote reruns "not committed" (01 longer-budget 63/85 %, 10 epsilon sweep and injected bugs) or journal-only numbers (lr sweeps, divergence traces, 03 first run).
- 04 integrity flag: `logs/run_bias_correction_{on,off}.log` have 4 decimals; committed `run_experiment.py` writes 6. Those two logs did not come from the script as committed.
- 04, 05 (and 03, mildly, for lr units) use summed mini-batch gradients; fix before any rerun.
- 10: patience schedule decayed lr to <=1e-5 by epoch 22; last 9 epochs idle.
- 07/08 logs contain wall-clock outliers (37,000 s epochs, likely Mac sleep); do not use them for estimates.
- Order by value per GPU hour: 07, 04, 09, then 08, 10, 02; 01, 03 are cheap CPU tidy-ups.
