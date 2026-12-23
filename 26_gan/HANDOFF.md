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
- wandb sync for c and d full runs: `kaggle kernels output` for c/d was still downloading (very slow, ~50 min per kernel, many sample PNGs) at hand-off. Re-run `kaggle kernels output srijan1upadhyay/gan26-c-nonsat-k2 -p kaggle/out_c` (same d) if offline-run-*-toozifqi (c) / *-2d0ckixn (d) lack a big .wandb, then `.venv/bin/wandb sync` those two dirs.
- Per-epoch samples dirs figures/samples_<tag>/ are NOT committed (b is 13 MB); sheets are.
- Then open the PR (paper otherwise complete: full run, figures, journal). Worktree note: paper/26-gan was checked out in another worktree, so work was done on a detached HEAD and pushed with `git push origin HEAD:paper/26-gan`.

## Open questions
- Net widths, lr, init and dropout rates are my choices (paper text gives none); not checked against authors' code.
- Max-norm on maxout weights was not added; may explain lr 0.1 divergence.
