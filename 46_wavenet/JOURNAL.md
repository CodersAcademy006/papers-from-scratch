# 46 - WaveNet

van den Oord et al. 2016, arXiv [1609.03499](https://arxiv.org/abs/1609.03499). Issue: #41.
Pure numpy, hand-written backward. Files: `wavenet.py` (model, backward, Adam, queue generation), `data.py`, `train.py`, `test_gradcheck.py`, `figures.py`, `run_kaggle.py`.

## Entry 1 - Setup and deviations (read first)

Status of this entry: code and gradcheck verified locally. No training result exists yet. Real runs go to Kaggle only (standing rule: the Mac is reserved for other work), so the results section below is empty until the notebook output is pulled and added as a later entry.

Deviations from the paper, all deliberate:
- **Scale.** Paper models have 3 blocks of dilations 1..512 at 16 kHz with 64-128 channels and train for days on GPUs. Mine: 32 residual channels, 64 skip channels, 2 blocks of dilations 1..256 (18 layers, 169k parameters), 8 kHz. Receptive field 1024 samples = 128 ms. A CPU run of about an hour cannot show intelligible speech; do not expect it.
- **Data.** Paper uses VCTK and TTS corpora (and conditions on text or speaker). Mine is unconditional, on 300 one-second clips from the public Google Speech Commands v0.02 test set (35 spoken words, many speakers), chosen by a fixed md5 order of the file name (not by word). 270 clips train, 30 clips held out (about 270 s and 30 s of audio at 8 kHz). Clips are resampled 16 kHz to 8 kHz (scipy `resample_poly`) and peak-normalised per clip to 0.95 before mu-law. The per-clip normalisation changes the amplitude statistics versus raw speech.
- **Input layer.** The paper's causal conv on one-hot input is implemented as two 256 x C embedding tables (one for x[t], one for x[t-1]); this is the same function.
- **Training details.** float32, Adam, lr 2e-3 with cosine decay to 10%, global-norm gradient clip at 1.0 (not in the paper), minibatch of 2 random crops of 1536 samples, loss on all positions of a crop (the first positions see zero padding). Residual branches initialised small (0.5/sqrt(C)). No conditioning, no dropout, no weight decay.
- **Metric.** Bits per sample = cross entropy in bits over the 256-way mu-law class of the next sample, so it measures the quantised signal and is comparable only within this setup. Reported on held-out clips two ways: all positions, and positions t >= 1023 only (full context for the 1024-sample receptive field, so all arms are scored on the same positions).
- Arms: `dilated2` (RF 1024), `dilated1` (RF 512, 9 layers), `undilated` (same 18 layers and parameter count as dilated2, all dilations 1, RF 20). Baselines on the same held-out samples: uniform 8 bits, unigram, and an order-1 count model fitted on the training samples (computed in `figures.py`).
- Planned Kaggle grid: 3 arms x 2 seeds, 1000 steps each, 3 jobs in parallel. Two seeds is not enough for a significance claim.

Paper facts used (written from memory of the paper, not re-read from the PDF in this session): mu-law companding `f(x) = sign(x) ln(1 + mu|x|) / ln(1 + mu)` with mu = 255 and 256 classes (Eq. 1); gated activation `z = tanh(W_f * x) . sigmoid(W_g * x)` (Eq. 2); residual and skip connections with a softmax output; joint probability factorised into conditionals through causal convolutions; dilation doubling per layer, repeated in blocks.

## Entry 2 - Design and the gradient

- Layout (B, T, C). Block: `a = shift(h, d) Wc0 + h Wc1 + b` (kernel size 2, left zero padding), `z = tanh(a_f) * sigmoid(a_g)`, `h' = h + z Wr + br`, `skip += z Ws + bs`. Head: `ReLU(skip) W1 -> ReLU -> W2 -> softmax`. The logit at t predicts sample t+1.
- Backward: `dz = dh Wr^T + dskip Ws^T`; `da_f = dz sig(g) (1 - tanh^2)`, `da_g = dz tanh(f) sig (1 - sig)`; `dh_in = dh + da Wc1^T`, plus `dh_in[:, t-d] += (da Wc0^T)[:, t]` (the shift transposed). Embedding gradients are one-hot matmuls.
- Fast generation (queue trick): every layer keeps a ring buffer of its last `d` inputs. A new sample costs one pass of 18 small layers instead of a full forward over the history. The buffers start at zero, matching the batch forward's zero padding.

## Entry 3 - Gradcheck (run locally, float64)

Command `python test_gradcheck.py`; log `logs/gradcheck.log`, `logs/gradcheck.json`, figure `figures/gradcheck_summary.png`. Net: 5 layers, dilations 1,2,4,1,2, C=4, S=6, batch 2 x 24 samples, loss masked on the first 3 positions, nonzero biases.
- All 41 parameter tensors against central differences (up to 60 entries per tensor, all entries for small tensors), eps 1e-4: worst median relative error 3.4e-8 (tol 1e-6).
- eps sweep 1e-1 to 1e-11: error is U-shaped, minimum 4.6e-9 at eps 1e-4; truncation error dominates above, float64 round-off below (4.8e-2 at 1e-11). A first run used eps 1e-6 for the main check and gave 3.2e-6 on `Wr_3`: round-off noise rather than a bug, since the sweep shows the same curve. The check eps was moved to the sweep minimum.
- Negative controls (known bugs injected into the backward): missing skip path into z, missing sigmoid derivative, wrong shift length. Worst tensor errors 1.0, 0.998, 0.93 (must exceed 1e-3, and do). With the sigmoid-derivative bug the eps sweep stays flat near 0.32 for every eps, the signature of a real bug as opposed to noise.
- Causality: changing x[15] leaves logits at t < 15 exactly unchanged. Receptive field: empirical (largest input offset that still changes the logit, plus 1) equals the formula `2 + sum(dilations)` (12 for this net).
- Fast vs batch: teacher-forced fast step logits equal the batch forward to 1.1e-16; fast and slow generation with shared uniforms give identical samples and logits within 1.1e-16 (60 samples).

## Entry 4 - Process notes

- `np.add.at` for the embedding gradient cost about 0.1 s per call; replaced with one-hot matmuls (gradcheck re-run, still passes). Step time on the Mac fell from about 1.0 s to about 0.55 s at B=2, T=1536.
- Speech Commands tarball: random access in a `.tar.gz` re-decompresses from the start for every file (300 clips took minutes); the loader now reads the archive in one pass.
- `download.tensorflow.org` presented a certificate for a different host in this environment; the loader uses the same object at `storage.googleapis.com/download.tensorflow.org/...`.
- Two local training runs were started and killed (no results kept) when the compute rule changed to Kaggle-only; their partial logs were deleted. Only a 13 s smoke (6 steps per arm, 40 clips, all three arms, fast/slow check, wav and figure output) was run locally, and its outputs were discarded.
- The smoke loader stops reading the tar early (first members, not hash order) so it stays under a minute; real runs read everything.

## Entry 5 - Results

Not yet run. To fill after the Kaggle pull: results table (`logs/results_table.md`), `figures/curves.png`, `figures/arms_bits.png`, `figures/spectrograms.png`, `figures/fast_vs_slow.png`, wavs in `samples/`. The run can answer whether receptive field (1024 vs 512 vs 20 at equal depth) changes held-out bits per sample on the same positions, and how far each arm is from the order-1 count baseline. It cannot show that the model produces intelligible speech, or that the ranking holds beyond 2 seeds and 1000 steps.

## Entry 6 - Kaggle run, results (2026-12-24)

Entry 5 above is the superseded placeholder. Deviations first: only 1000 training steps per arm (2 seeds, 360 to 380 s each; the step count, not a deadline, ended every run, `stopped: steps`), 2 blocks of dilations 1..256, 32 residual channels, 270 one-second Speech Commands clips with 30 held out, 8 kHz, unconditional. The notebook as a whole took 864 s, far under its deadline, so the budget was the step count I set, not Kaggle. Logs `logs_kaggle/`, figures `figures_kaggle/`. Gradcheck passed (every tensor about 1e-8 or smaller) and the fast (queue) generation matches the slow one (max logit difference 1.1e-16, 0 differing samples).

Held-out bits per sample (lower is better), positions t >= 1023 so every arm sees full context, mean [min, max] over 2 seeds:

| arm | receptive field | layers | params | held-out bits | next-sample accuracy |
|---|---|---|---|---|---|
| undilated | 20 samples (2 ms) | 18 | 169k | 5.131 [5.123, 5.139] | 0.094 |
| dilated2 | 1024 (128 ms) | 18 | 169k | 5.228 [5.212, 5.244] | 0.092 |
| dilated1 | 513 (64 ms) | 9 | 103k | 5.343 [5.335, 5.350] | 0.091 |

Baselines on the same samples: uniform 8.000, unigram 7.189, order-1 count model 5.458 bits.

What it shows: all three models beat the order-1 count model by 0.1 to 0.3 bits and the unigram baseline by about 2 bits, so they learned the local waveform statistics. The long receptive field gave NO benefit here: the undilated net with RF 20 is the best (5.131), better than the RF 1024 net (5.228) at the same depth and parameter count, with seed ranges that do not overlap (5.123 to 5.139 vs 5.212 to 5.244). The paper's claim that dilation buys useful long context is not supported at this scale.

What it does not show: that dilation is useless. 1000 steps is too short for the long-range taps to be learned, the data is 270 s of speech and the model is tiny, and the longer-RF nets are likely slower to train. This is a training-budget result. I did not listen to the generated wav samples and make no speech-quality claim. Next step if continued: many more steps, then compare again.

## Entry 7 - Long rerun, setup (issue #116, no results yet)

Looked for a bug behind the inverted ordering first. Backward, causality, receptive field and fast generation checks all pass. The comparison itself was unfair: loss was taken over every position of a 1536-sample crop, so for RF 1024 1023 of 1536 targets (two thirds) were predicted from zero-padded context, while eval scores only t >= 1023. RF 20 is hardly affected. How much of the gap this explains is not measured.

Changes, same for all arms: loss on t >= 1023 only, crop 2047 (1024 targets), 20000 steps, 2000 clips, final score on every held-out target once, checkpoint at each eval. The success bar is in issue #116 and was written before the run. Kernel `tools/kaggle/queue/46_wavenet_long/`. Local checks: smoke and a 4-step pass through the driver's full path, outputs discarded.

## Entry 8 - long rerun results (issue #116)

20000 steps, all arms finished. Held-out bits (t >= 1023), seeds 0/1: dilated2 4.569/4.578, dilated1 4.616/4.616, undilated 4.672/4.677; order-1 5.621. Bar met (gap 0.101). Narrow: 2 seeds, dilation claim only, no listening test. Raw: logs_kaggle_long/.
