# 21 — Language Models are Few-Shot Learners (GPT-3)

Brown et al., OpenAI 2020, arXiv 2005.14165. Issue: #16 (decisions are commented there as they were taken). Category E (Transformer / LLM).

numpy only, manual backward, no autograd. Real data: WikiText-2 raw (same BPE tokens as `20_gpt2`). Status: code, gradcheck and the local SMOKE are done; the full ladder is queued as a Kaggle CPU notebook and has NOT run. There are no full-run results in this file yet, so the README box stays unticked.

---

## Deviations first

- Scale is about 1e-6 of the paper. Largest model here: 0.78M parameters (0.67M non-embedding) vs 175B. Context 128 vs 2048. Vocabulary 1024 (byte-level BPE, 768 merges) vs 50,257. Training data 4.24M tokens of WikiText-2 vs 300B tokens of filtered Common Crawl + books + Wikipedia. One token budget for every model (2000 steps x 16 x 128 = 4.10M tokens, 0.97 of an epoch of train, windows sampled at random) vs 300B.
- Few-shot / in-context learning at the paper's level is NOT reproducible at this scale and is not claimed. Paper section 3.9.2 (word scrambling) shows even 13B models near zero on most of the tasks; models here have 6.6k to 671k non-embedding parameters. What is measured instead is described below, each against a control and with a confidence interval. Any positive result is only reported if the interval excludes zero.
- Model sizes follow the SHAPE of Table 2.1 (depth grows with width, d_head fixed, d_ff = 4 d_model) but not its numbers: table 2.1 starts at 12 layers / d 768. Ladder here (layers, d, heads, non-embedding params): xxs (2, 16, 1) 6.6k; xs (2, 32, 2) 25k; s (3, 48, 3) 85k; m (4, 64, 4) 200k; l (6, 96, 6) 671k. d_head = 16 everywhere (paper 64 to 128). The paper's models were chosen for GPU layout, not on a clean ratio, so a "ratio following the table" is only approximate: paper d/L runs 43 to 128 (excluding the odd 175B), here 8 to 16.
- Learning rate is 1e-3 for all sizes (paper: 6e-4 down to 0.6e-4, falling with size). At this scale one LR for all was the simplest decision; it favours the small models a bit less than a per-size sweep would. No LR sweep was done.
- The sparse attention is a MASK on the dense score matrix (position i sees j in (i-16, i]). Numerically exactly what a banded kernel computes, but there is no speed or memory gain in numpy, so nothing here says anything about the cost side of sparse attention. The paper says "alternating dense and locally banded sparse attention patterns, similar to the Sparse Transformer"; it does not give the band width. 16 of 128 (1/8 of the context) is my choice, layer 0 is dense, layers 1, 3, 5 are banded.
- "Related passages" cloze and the scramble word list are my own constructions (the paper's list [Nor09] is not available). The scramble words are the most frequent 5 to 10 letter words of the WikiText-2 train split, not a general word-frequency list.
- Loss versus N uses non-embedding parameters (as in Kaplan et al. 2020, which the paper follows). Paper Fig 3.1 plots loss against compute, not against N; here compute is proportional to N at a fixed token budget, so the two coincide up to the embedding/attention terms, but the exponents are not directly comparable to the paper's.
- The 3-parameter fit L = a N^-alpha + c has 5 points. It is not identifiable: see Entry 4.

## Entry 1 — What the paper says that is testable here

Read with `pdftotext`. Section 2.1: "the same model and architecture as GPT-2, including the modified initialization, pre-normalization and reversible tokenization, with the exception that we use alternating dense and locally banded sparse attention patterns in the layers of the transformer, similar to the Sparse Transformer." Table 2.1: 8 sizes 125M to 175B, d_ff = 4 d_model, batch 0.5M to 3.2M tokens, LR 6e-4 down to 0.6e-4, all trained on 300B tokens. Section 3 / Fig 3.1: validation loss follows a power law in compute. Section 3.9.2: word scrambling (cycle letters, anagrams, random insertion, reversed words), 10,000 words each, few-shot accuracy rises smoothly with size, small models near zero. Everything else (LAMBADA, SuperGLUE, translation, arithmetic, news generation) needs a model about 1e6 times larger and is out of reach.

## Entry 2 — Implementation

- `gpt3.py`: `20_gpt2/gpt2.py` (PR #68) with `cfg["attn"]` = `dense | alt | band` and `cfg["win"]`. `win_of(cfg, l)` returns the band width of layer l. The mask is `tri(T) & ~tri(T, k=-win)`. Backward needs no change: masked entries have attention weight exactly 0, so softmax backward gives exactly 0 gradient to them. That is the claim the gradcheck tests.
- `data.py`: unchanged from `20_gpt2` (byte-level BPE, baselines). The local parquet files were copied from an earlier Kaggle run folder because the HF download is unreliable from here.
- `train.py`: GPT-2 training loop (AdamW, warmup + cosine, clip 1, dropout 0.1), fixed token budget, deadline checked inside the loop (the LR schedule follows whichever of steps or time ends first and the run is flagged `stopped_early` so it is excluded from the fit), ICL probes at the end, 24 train keys + eval keys + ~70 ICL keys logged to wandb (project papers-from-scratch, group 21_gpt3).
- `icl.py`: the two probes (Entry 5). `fit.py`: scaling fit, tables, figures. `pipeline.py`: 14 single-thread jobs, 4 in parallel, longest first: 5 sizes x {alt, dense} at seed 0, plus seeds 1 and 2 of alt for xxs and xs for the seed noise. Each job is given the time left until the global deadline.

## Entry 3 — Gradcheck of banded vs full attention (float64, `logs/gradcheck.log`)

First run, all green. 36 tensors, worst per-tensor median relative error at eps 1e-6: dense 7.9e-8, alt 1.0e-7, band 1.4e-7.

eps sweep (worst median / median of medians), the truncation-versus-roundoff shape is the evidence that the remaining error is arithmetic noise:

| eps | alt | band |
|---|---|---|
| 1e-3 | 1.1e-6 / 4.0e-8 | 1.3e-6 / 6.2e-8 |
| 1e-5 | 9.5e-9 / 9.9e-11 | 1.3e-8 / 1.3e-10 |
| 1e-7 | 1.4e-6 / 8.7e-9 | 1.4e-6 / 1.1e-8 |

Negative controls, each must fail and does: `bandstale` (backward uses the attention of the UNBANDED softmax) 0.45 on alt, 0.39 on band; wrong `scale` 0.34; wrong `gelu` 0.30; dropped residual `skip` 1.0.

Structure checks, exact: attention is 0.0 outside the band and rows sum to 1 within 2.2e-16; win >= T gives logits identical to dense (0.0 difference) while band != dense (0.65); receptive field: with 1 banded layer of window 3, a token more than 2 positions back changes nothing (0.0), with 2 stacked banded layers nothing beyond 4 (0.0), while tokens inside the reach do change the logit (sanity, 0.74 and 0.017). Negative control `noband` (band mask removed) breaks it (1.3). Causality (no future leakage) is exactly 0.0 for dense and alt. The receptive-field result matters beyond the test: stacked banded layers reach L*(win-1), and in the alternating GPT-3 pattern the dense layers give every position the whole prefix anyway.

## Entry 4 — Smoke run on real data (LOCAL, 40 steps per model, not a result)

`python pipeline.py smoke`, every code path on the real WikiText-2 tokens: all 14 jobs, ICL probes (24 cloze targets, 8 scramble items), fit, figures, offline wandb. 40 steps is 80k tokens, loss is still about 6.0 to 6.7 (uniform is 6.93, unigram 6.0, bigram 4.17), so the fit slope in the smoke (alpha 0.022, c pinned at 0) says nothing about scaling; it only shows the code runs. The smoke ICL numbers (accuracy 0.12 = 1 of 8) are noise by construction. Committed under `logs_smoke/` and `figures_smoke/`. Full-run numbers will be added here after the Kaggle run, in a new entry, not in this one.

How the full fit will be read (decided before seeing data): with 5 sizes the 3-parameter fit is solved by scanning c in [0, min loss) and solving (a, alpha) by log-space least squares; the spread comes from a parametric bootstrap with the seed-to-seed std measured on the xxs and xs replicates (3 seeds each; dense borrows the alt sigma). If c is pinned at the boundary 0 in a large part of the redraws, or the alpha interval is wide, the honest statement is that c and alpha trade off and 5 points cannot separate them; the c = 0 pure power law (2 parameters, 3 dof) is reported next to it. The interval covers seed noise only, not the choice of functional form.

## Entry 5 — What the ICL probes measure (decided before running)

A. Cloze on held-out WikiText-2 validation. 40-token blocks; the target block is scored on its tokens 8 to 39. Prefix of k = 0, 1, 2 blocks, either random or the nearest by tf-idf cosine to the target (blocks adjacent to the target are excluded from both, so topic is shared but the text does not flow into the target). The quantity that counts is the PAIRED difference loss(random k) - loss(related k): same positions, same length, only content differs. loss(k=0) against loss(k>0) is also written down but is confounded by position (later positions have more context). Control with a known answer: prefix = the target itself (copying); if even that is not detected the model has no in-context copying at all.

B. Word tasks, a miniature of 3.9.2: reversed word (RW), all-but-first-and-last letters shuffled (A1), and COPY (x = x), 0, 1, 5 demos, 100 words, scored by ranking the true word among 19 same-length candidates (chance 5%), 95% Wilson interval. The model-free baseline "pick the most frequent candidate" is reported too, because frequency alone beats chance.

Claim rule: a task or probe counts as showing in-context learning only if its interval excludes the chance / zero value AND the k>0 result beats the k=0 result by more than the interval. Everything else is written as "not measurable at this scale".

## Entry 6 - Results, local Mac run (2026-12-24)

`python3 pipeline.py full 120 2000` on the Mac (offline wandb, single-thread BLAS, jobs in parallel), about 100 min, every job finished (rc 0). Same data as paper 20: byte-level BPE V=1024, 4.24M train tokens, 444k val tokens. 5 sizes (xxs 6.6k to l 671k non-embedding params) x dense vs banded-alternating attention, 2000 steps each, seed 0; seeds 1 and 2 for xxs and xs (alt only). Raw `logs/*.json`, `logs/train_*.log`, samples `logs/samples_*.txt`, fit `logs/ladder_fit.json`, run log `logs_local_full.out`; figures `figures/scaling_law.png`, `alt_vs_dense.png`, `icl.png`; tables `figures/summary.md`. wandb is offline only (not synced). The Kaggle copy was never launched; this local run replaces it.

**Scale and baselines first.** Val loss (nats/token) on the same split: unigram 6.00, bigram 4.17, uniform 6.93. Every model is tiny and trained for 2000 steps; the largest model (4.16 alt, 4.18 dense) only just reaches the bigram baseline. So these are small-scale curves of the paper's laws, not working language models.

| size | non-emb params | val loss alt | val loss dense | alt - dense |
|---|---|---|---|---|
| xxs | 6,560 | 5.060 | 5.069 | -0.009 |
| xs | 25,408 | 4.691 | 4.705 | -0.014 |
| s | 84,816 | 4.477 | 4.505 | -0.029 |
| m | 199,936 | 4.335 | 4.377 | -0.041 |
| l | 671,040 | 4.163 | 4.182 | -0.019 |

- **Loss falls smoothly with size.** Power-law fit loss = a N^-alpha + c: alpha 0.042 (alt) and 0.041 (dense) with c pinned at 0; the bootstrap CI on alt is wide (alpha 0.040 to 0.224, c hit its zero boundary in 77% of redraws). The paper (Kaplan fit) reports alpha about 0.076 for parameters; with five points, one seed and a floor-free fit I cannot claim agreement or disagreement. Replicate-seed spread is about 0.0105 nats (xs alt 4.691/4.684/4.681; xxs alt 5.060/5.084/5.060).
- **Banded-alternating attention is slightly better than dense at every size** (0.009 to 0.041 nats). Only the m gap (0.041) and s gap (0.029) clearly exceed the 0.0105 seed sigma; the others are within about 1-2 sigma, and dense has no replicate seeds. In-sample, single seed; not a significance claim.
- **In-context probes are at noise level.** Cloze/copy/few-shot accuracy sits around chance (0.05) to the model-free frequency prior (0.06) for all sizes and shot counts (k=0/1/5). The only measurable trend is the relative cloze gain over random, which rises with size (alt 0.003 to 0.030, dense 0.006 to 0.033, bootstrap CIs exclude 0), meaning slightly better ranking of the right word, not task learning. The paper's few-shot-improves-with-scale result is NOT reproduced here; the models are too small.
- Gradcheck of banded vs full attention is Entry 3 (re-run on the build before this run, passed).
