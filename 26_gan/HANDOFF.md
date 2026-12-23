# 26_gan HANDOFF

Branch: paper/26-gan. Issue: #21 (open, do not close).

## Done
- layers.py (Linear, Maxout, ReLU, Sigmoid, Dropout, hand backward), gan.py (G/D, both G losses, SGD momentum).
- test_gradcheck.py green (D path, G-through-D, both losses); figures/gradcheck_summary.png, logs/gradcheck.log.
- metrics.py (Parzen with sigma CV, NN-to-train distance, pairwise diversity, own numpy classifier).
- train.py (Algorithm 1, wandb live/offline, deadline, divergence guard). Smoke run on real MNIST passed all paths.
- lr_probe.py: lr 0.1 diverges (67 iters), 0.05 D wins, 0.01/0.005 balanced (figures/lr_probe.png).
- parzen_baselines.py: blurred real images score 236 nats > real train images 145 (figures/parzen_baselines.png).
- JOURNAL.md entries 1-6.

## Done 12-24
- All 4 kernels COMPLETE, outputs pulled (kaggle/out_a..d, gitignored-by-not-adding; do not commit). logs/, figures/ (curves, eval, sheet, nn for a-d), JOURNAL entries 7-9 committed and pushed. Results: a collapse (1 class), b saturated G (noise), c k=2 works (Parzen +100.9, 10 classes), d ok (+14.4, 9 classes).
- wandb synced: a (2d7qrfux), b (mv08se13).

## Remaining
- wandb for a-d all synced (12-24). PR opened from paper/26-gan. Per-epoch samples dirs not committed (sheets are).
- Note: branch was pushed from a detached HEAD (`git push origin HEAD:paper/26-gan`) because another worktree holds the branch.

## Open questions
- Net widths, lr, init and dropout rates are my choices (paper text gives none); not checked against authors' code.
- Max-norm on maxout weights was not added; may explain lr 0.1 divergence.
