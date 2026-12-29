# Audit: papers 21-30

Read-only. Nothing trained or run except log parsing. Hours are estimates of Kaggle wall time (not measured), excluding code writing.
"Match" = report headline numbers agree with committed log files (checked by parsing the logs for 21, 22, 23, 24, 28, 29; by reading them for 25, 26, 27, 30).

| # | Paper | Grade | Headline matches log? | Code gaps vs paper | Smallest run to raise grade | Hours / hardware |
|---|---|---|---|---|---|---|
| 21 | GPT-3 | FAILED (few-shot not shown; only dense vs banded and a loss-vs-size curve) | Yes: `21_gpt3/logs/{size}_{attn}_s{n}.json`, `figures/summary.md`, `logs/ladder_fit.json` | Few-shot tasks of the paper; scale (max 0.78M params, 2000 steps); only 8 scramble/cloze-style home-made probes | Full claim INFEASIBLE: needs ~1e9+ params and ~1e11 tokens. To PARTIAL: CuPy port, 3 sizes about 1M/5M/20M, ~100M+ tokens, show copy/induction gain rising with size (may still be null) | ~10-12 h T4 (two or more sessions) |
| 22 | LoRA | PARTIAL (MLP on rotated MNIST, no transformer; r=4 only ties last-layer-only, p=0.76; r=8 is 1 pt below full FT) | Yes: `22_lora/logs/results_full.json`, `results_full.md` | LoRA on attention Wq/Wv; pretrained transformer; adapter / prefix / bias-only baselines; LoRA dropout | Small pretrained GPT (reuse 20_gpt2 code), adapt to a text task: full FT vs LoRA r in {1,4,16} vs bias-only vs adapter, 3 seeds | 4-6 h Kaggle CPU, or 1-2 h T4 |
| 23 | Sparsely-gated MoE | REPRODUCED, small scale, 1 seed (16 experts 33.87 vs dense 36.30 test ppl; balancing losses stop collapse) | Yes: `23_moe_sparse/logs/*.json`, `results_table.md` | Hierarchical gating, data/model parallelism; MoE runs have extra gate matmul not charged to baseline; no wider-dense control | 3 seeds, step-matched: dense, moe16, moe16_nobal (balanced/unbalanced currently have unequal budgets) | ~2-3 h Kaggle CPU |
| 24 | Word2Vec | REPRODUCED at text8 scale for "vectors carry linear analogies" (SG 0.21-0.28, WordSim 0.66-0.69). SG vs CBOW comparison NOT valid (6x fewer CBOW updates) | Yes: `24_word2vec/logs_kaggle/*_results.json`, `results_table.md` | Phrase detection (1310.4546), NCE baseline, subsampling / k ablation | CBOW at 18 epochs (equal updates); SG with and without subsampling; 2 more seeds for SG ns/hs | ~4 h Kaggle CPU |
| 25 | BPE | PARTIAL (algorithm matches subword-nmt; the paper's claim, better NMT on rare words, never tested) | Yes: `25_bpe_tokenizer/logs/results.json`, `compare_subword_nmt_*.json`, `test_bpe.log` | Entire NMT experiment: word-level vs BPE vs joint BPE, BLEU, unigram/rare-word F1, dictionary back-off | Small attention seq2seq (17_bahdanau code, CuPy) on Europarl de-en subset: word vs joint BPE, BLEU + rare-word F1 | ~8-10 h T4 |
| 26 | GAN | PARTIAL (only the k=2 run works, 1 seed, Parzen 100.9 vs paper 225; paper-default k=1 collapses to one class) | Yes: `26_gan/logs/final_*.json`, `parzen_baselines.log` | Maxout max-norm; paper hyperparameters unknown; TFD/CIFAR; interpolation figure | k=1 and k=2 with max-norm, 3 seeds, 60-200 epochs; need stable all-class result | ~4-8 h Kaggle CPU (60 ep was ~1 h per run); no GPU needed |
| 27 | DCGAN | PARTIAL (stable 12-epoch training, 10 classes; no guideline ablation, no representation-learning result) | Yes: `27_dcgan/logs_kaggle/eval_gen_kaggle.json`, `train_kaggle.json` | D-feature classification (paper's main quantitative claim), vector arithmetic, LSUN/faces; BN running stats not saved | D features + linear classifier on 1k labels vs random-init D and raw pixels: weights already in `logs_kaggle/params_kaggle.npz` (c=64, d=32), no retrain. Then no-BN / guideline ablation | 0.5 h Kaggle CPU for features; +3-4 h CPU for 2 ablation runs |
| 28 | VAE | REPRODUCED (AEVB trains; latent-size sweep; corrected HMC/IS marginal likelihood on 200 images). No baseline comparison | Yes: `28_vae/logs/history_nz*.json`, `logs_kaggle/marginal_ll.json` | Wake-sleep and MCEM baselines (Fig 2/3), Frey Face, Gaussian decoder | Wake-sleep at the same Nz values; converged Nz=3 model for the marginal-likelihood numbers | ~4 h Kaggle CPU |
| 29 | StyleGAN | FAILED (mapping net makes FD worse, 20.3 vs 12.3; mixing reg collapses 1 of 3 seeds; noise has no effect) | Yes: `29_stylegan/logs_kaggle/final_*.json`, `results_table.md` | Progressive growing, equalized lr, R1, minibatch stddev, bilinear up, traditional-generator baseline (`nomap` is still AdaIN), separability | 10-20x longer (20k-40k steps), map lr multiplier {0.01, 0.1, 1}, 3 seeds. Outcome may stay negative | ~8 h Kaggle CPU (9 runs x 2000 steps took 23 min), or ~2-3 h T4 |
| 30 | DDPM | FAILED (7,550 steps; samples mostly fragments; no quality metric) | Yes: `30_ddpm/logs/train_kaggle.json` (loss 0.0195) | Self-attention, dropout, flips, FID/IS, NLL, mu- vs eps-prediction ablation (paper Table 2) | CuPy port, same U-Net, ~100k steps, classifier-feature FD + class entropy over 1k+ samples | ~3-4 h T4 (CPU at 0.22 steps/s is INFEASIBLE: ~5 days) |

## Short notes

- Counts: REPRODUCED 3 (23, 24, 28), PARTIAL 4 (22, 25, 26, 27), FAILED 3 (21, 29, 30). All three REPRODUCED are scaled-down, and 23 is single-seed, 28 has no baselines.
- All 10 headline numbers trace to committed logs. All figures referenced by the 10 report.tex files exist on disk.
- The reports are candid: each states most of the weaknesses above itself. The problem is evidence, not reporting.
- Weak gradchecks (no injected-bug control): 24, 27, 28, 30.
- 21: journal says about 100 min run time, log says 65.3 min (report already flags it).
- 25: the 5,000-line compare json has no matching line in the Kaggle log (report flags it).
- 27: `eval_gen.py` defaults `--c 128`, saved weights are c=64; rerun needs `--c 64 --d 32`.
- 28: `logs/marginal_ll.json` and `figures/marginal_ll.png` still hold the broken first estimate (-170.5); use `logs_kaggle/`.
- 30: no kernel stdout committed, stop condition unverifiable.
- Cheapest upgrades first: 27 (features from saved weights), 23 (seeds), 26 (CPU reruns), 22, then 30 (needs GPU port).
- T4 hours assume a CuPy port gives a large speed-up over Kaggle CPU; not measured.
