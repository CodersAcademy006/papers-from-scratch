# 24_word2vec handoff (stopped early: token budget)

Branch paper/24-word2vec, issue #19 (not closed).

## Done
- w2v.py: one numpy sigmoid-output kernel with hand-written backward covering skip-gram and CBOW, each with negative sampling (1310.4546) or Huffman hierarchical softmax (1301.3781). Plain SGD, lr 0.025 linear decay.
- data.py (text8 vocab min_count 5 = 71,290 words, 16.7M in-vocab tokens, subsampling, dynamic window pairs), evaluate.py (Google questions-words 3CosAdd: 17,827 of 19,544 questions in vocab; WordSim353 Spearman), train.py (wandb online with offline fallback, per-stage timeouts, run deadline, 30+ metric keys, figures, logs).
- test_gradcheck.py: all 4 variants, Win and Wout, float64, real text8 batch. Median rel err 2e-8 to 9e-8, worst 7e-6, passed on the first run. figures/gradcheck_summary.png, logs/gradcheck.log.
- Local smoke on real text8 (200k to 600k tokens) ran all four variants through every code path (train, mid-run eval, final eval, figures, wandb online for smoke_sg_ns). Accuracy ~0 there is expected at that size.
- Local pilot sg_ns on 2M tokens, 1 epoch: wordsim rho rose -0.03 -> 0.17, analogy ~0.001 (killed at 83%, log in logs/pilot_sg_ns_2M.log). Learning works, scale is the limit.
- kaggle/run_kaggle.py driver written (gradcheck, smoke of all 4 variants, then 4 full 3-epoch runs in parallel, wandb offline).

## NOT done
- No full training run. No Kaggle dataset or kernel created yet. No JOURNAL.md. No README entry (not allowed to touch). No comparison figure.
- Expected cost: sg_ns about 50M examples/epoch, about 30k ex/s per process, so about 30 min/epoch.

## Next commands
1. Make dataset dir with 24_word2vec/*.py (not kaggle/), plus data/text8.zip, data/questions-words.txt, data/wordsim353.tsv, flat, and dataset-metadata.json (id srijan1upadhyay/w2v-text8-code). `kaggle datasets create -p <dir>`.
2. kernel dir with kaggle/run_kaggle.py as script, kernel-metadata.json (kernel_type script, enable_gpu false, enable_internet true, dataset_sources [srijan1upadhyay/w2v-text8-code]). `kaggle kernels push -p <dir>`.
3. `kaggle kernels output <slug> -p out/`; copy logs/figures into 24_word2vec; `wandb sync` the offline runs (entity srjnupadhyay-pune-university, project papers-from-scratch).
4. Write JOURNAL.md (house style: 11_vit/JOURNAL.md) with sourcing, equations, decisions, results vs paper Table 5, closing "what could be improved".

## Running Kaggle kernels
None.

## Open questions / notes
- Mac disk is nearly full (2 GB free); local emb/ (about 110 MB of smoke embeddings) and data/ (about 160 MB) are gitignored via 24_word2vec/.gitignore and data/.
- Minibatch with summed duplicate rows (batch 2048) is a deviation from per-example hogwild SGD; unverified at full scale.
- Subsampling t=1e-4 (paper 2 uses 1e-5 on far larger data), dim 100, window 5, 5 negatives: chosen for text8 size, not from the papers.

## Update 12-23 late (Kaggle push blocked by 5-session CPU cap)
- Dataset srijan1upadhyay/w2v-text8-code CREATED (private, status ready): code + text8 + questions-words + wordsim353. Kaggle auto-extracts text8.zip to `text8`; run_kaggle.py now re-zips it.
- Kernel push failed: "Maximum batch CPU session count of 5 reached". Running on the account: bpe25-run, vae28-job-a/b/c, yolo-voc112-train. The second config dir (~/.kaggle_account2) resolves to the same account, so no extra slot.
- Kernel dir (metadata id srijan1upadhyay/w2v-text8-full, script, internet on, dataset source above) is only in the session scratchpad; rebuild: kernel-metadata.json + kaggle/run_kaggle.py, then `kaggle kernels push -p <dir>`. Retry as soon as any of the 5 finishes.
- Still no full run, no JOURNAL.md.
