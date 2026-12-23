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

## Half done
- Four Kaggle CPU kernels were pushed and were RUNNING at last check (not verified finished; no results fetched):
  srijan1upadhyay/gan26-a-nonsat-lr01, gan26-b-minimax-lr01, gan26-c-nonsat-k2, gan26-d-nonsat-lr02.
  Dataset: srijan1upadhyay/gan26-src (copy of source files; kaggle/dataset). Each: 60 epochs, wandb OFFLINE.
- No headline training numbers yet. Results, per-run figures, closing "what could be improved" are missing from JOURNAL.md.

## Next commands (from 26_gan/)
    kaggle kernels status srijan1upadhyay/gan26-a-nonsat-lr01      # repeat for b, c, d
    kaggle kernels output srijan1upadhyay/gan26-a-nonsat-lr01 -p kaggle/out_a   # repeat; out_logs/out_figures/out_wandb/out_checkpoints
    cp kaggle/out_a/out_logs/*gan26-a* logs/ ; copy out_figures/samples_<tag> into figures/ ; checkpoints/<tag>.npz into checkpoints/
    /Users/srijanupadhyay/Desktop/Project/papers-from-scratch/.venv/bin/python figures.py gan26-a-nonsat-lr01
    wandb sync kaggle/out_a/out_wandb/offline-run-*   (project papers-from-scratch, entity srjnupadhyay-pune-university, group 26_gan; host is a custom server, check WANDB_BASE_URL)
Then write JOURNAL results (a vs b vs c vs d: D loss vs 2 ln2, D(G(z)), Parzen, nn_ratio, class histogram, any collapse) and the closing section.
If a kernel failed, read its log, record the real failure in JOURNAL, fix, re-push.

## Open questions
- Net widths, lr, init and dropout rates are my choices (paper text gives none); not checked against authors' code.
- Max-norm on maxout weights was not added; may explain lr 0.1 divergence.
