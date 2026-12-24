# 47 — Tacotron 2: Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions

Shen, Pang, Weiss et al. ICASSP 2018. arXiv:[1712.05884](https://arxiv.org/abs/1712.05884). Issue #42.

---

## Entry 1 — Deviations FIRST, setup (2026-12-24)

What the paper builds: a sequence-to-sequence spectrogram predictor (characters to 80-bin mel frames at 12.5 ms hop, 24 kHz) plus a modified WaveNet vocoder, trained on 24.6 h of one speaker. This folder builds ONLY the spectrogram predictor, heavily scaled down. Deviations from the paper:

| Item | Paper | Here |
|---|---|---|
| Vocoder | modified WaveNet (MoL output) | none; Griffin-Lim (60 iterations, mel to linear by pseudo-inverse) for audio previews only. Paper 46 is the WaveNet folder |
| Data | LJSpeech-like internal 24.6 h set | LJSpeech 1.1 (public domain), only utterances with normalised text of at most 50 characters (1,218 of 13,100 clips, about 3 s each); see Entry 3 for how many were actually downloaded |
| Audio | 24 kHz, 50 ms window, 12.5 ms hop, 80 mels | 11,025 Hz, 1024-sample window, 512 hop (46 ms), 40 mels, log magnitude mel, global mean/std normalisation |
| Encoder | 3 conv (512 ch, k5, BN, dropout) + BiLSTM 256 per direction | 2 conv (64 ch, k5, ReLU, no BN, no dropout) + BiLSTM 64 per direction (annotation 128) |
| Attention | location-sensitive, 128-d, 32 filters of length 31 | location-sensitive, 64-d, 8 filters of length 9 (text is at most 50 chars) |
| Decoder | prenet 2x256, 2 x LSTM 1024, r = 1 frame per step | prenet 2x64 (dropout 0.5), 1 x LSTM 128, r = 2 frames per step (halves the Python loop) |
| Post-net | 5 conv, 512 ch | 3 conv, 64 ch (tanh, last layer linear, residual) |
| Regularisation | zoneout 0.1 in LSTMs, L2 1e-6, prenet dropout at inference | none of the first two; prenet dropout only in training, inference is deterministic |
| Optimiser | Adam lr 1e-3 decaying, batch 64, hundreds of thousands of steps | Adam lr 1e-3 halving every 4000 steps, grad-clip 1.0, batch 16, minutes to a few hours of CPU |

Kept from the paper: character input, location-sensitive attention fed with the cumulative attention weights, the context vector concatenated with the prenet output as LSTM input, the output projection of [LSTM output ; context], the stop-token logit trained with BCE, the post-net residual with MSE before and after it, teacher forcing in training, free running with the stop token at inference.

Everything is numpy: LSTM cell, convolutions (im2col), attention, prenet dropout, Adam, and every backward pass are hand written (`tacotron2.py`). The mel front end (`audio.py`) is numpy FFT; scipy is used once in `prep_data.py` to resample 22,050 to 11,025 Hz.

Reuse from earlier folders: the masked scan with held state at padded positions (15/17), the additive-attention softmax backward (17), the gradcheck harness style with eps sweep (14/15/17). The LSTM here is the modern cell with a forget gate (paper 14 is the 1997 cell without one).

## Entry 2 — Gradcheck (2026-12-24)

`test_gradcheck.py`, float64, padded text and padded frames, fixed dropout masks, weights perturbed by N(0, 0.3). All 31 parameter tensors pass at eps 1e-6 (median relative error 1e-10 to 3.5e-7; `logs/gradcheck.log`, `figures/gradcheck_summary.png`). The eps sweep over 8 tensors that cover every path (attention, location conv, decoder LSTM, prenet, encoder LSTM, encoder conv, post-net, stop head) shows the V/U shape: error falls with eps down to about 1e-4 (truncation error) and rises again toward 1e-9 (float64 round-off). So the residual error is numeric noise, not a gradient bug, which would stay flat across eps.

Negative controls (known bugs injected through `tacotron2.BUGS`): dropping the gradient that flows through the cumulative attention weights is caught (Wq median 1.5e-2, va 3.3e-2); ignoring the prenet dropout mask in the backward pass is caught (p1w median 1.0). Both are far above the 1e-5 bar that the correct code meets.

Bug found by the check: the first version assigned the location-filter gradient (`G["Kf"] = ...`) inside the decoder loop instead of accumulating, so only the last step counted. The check reported median rel err 1.0 on Kf only, every other tensor passed. Fixed with `+=`.

## Entry 3 — Real-data smoke, what is and is not established (2026-12-24)

Data: `prep_data.py` streams the LJSpeech 1.1 tar.bz2 with curl and keeps utterances whose normalised text is at most 50 characters. The tar is in random order, so the whole 2.7 GB has to be decoded to collect all 1,218; the local download stopped at its 900 s cap with 498 clips (frames at hop 512: min 24, median 57, max 118; `logs/prep_data.log`). Medians are about 39 characters and 59 frames, so r = 2 gives about 30 decoder steps per utterance.

Smoke (`run_kaggle.py --smoke`, `logs/smoke.log`): 60 real clips, 12 steps, every code path ran: teacher-forced loss, prenet dropout, Adam, eval, free-running decode with the stop token, alignment statistics, wandb offline, figures, Griffin-Lim wavs. It exits 0 (248 s on a Mac at load 30, most of it the download). The smoke model is untrained, so its alignment numbers and figures mean nothing and were not kept.

NOT established: no training run has been done anywhere yet. The user moved all compute to Kaggle, so there is no result that the attention alignment emerges, no loss curve and no audio sample. The notebook (`tools/kaggle/queue/47_tacotron2/`) trains the paper's location-sensitive attention and a no-location ablation side by side for 120 minutes and will produce `figures/training_curves.png`, `alignment_evolution.png` (one fixed utterance over training), `alignment_final.png` (teacher forced and free running), `mel_samples.png` and Griffin-Lim wavs. What to read there: `align_corr` (Pearson of the attention centroid against the decoder step, 1 means a clean monotonic diagonal), `align_diag` (attention mass within a band around the straight line, uniform attention gives about 0.27) and `free_stop_ratio` (decoder steps before the stop token divided by the true count, 1 is right, 2 means it never stopped).

Open risks to report once results are in: the paper trains for days on 24 h of speech, this run gets about two hours of CPU on at most 1.2k short clips with a 0.36M parameter model, so alignment may not form; a failed alignment would still be a valid finding, and the ablation shows whether location features matter at this scale. Single seed, no confidence interval.

Wandb: more than 15 distinct keys per run. Per step: loss, L_pre, L_post, L_stop, grad_norm, clip_scale, lr, frames_per_s, step_secs, w_norm, upd_norm, upd_over_w, gnorm_enc, gnorm_att, gnorm_dec, gnorm_post. Per eval: val_L_pre, val_L_post, val_L_stop, val_loss, align_focus, align_corr, align_diag, align_entropy, free_stop_ratio, free_align_corr, free_align_diag, eval_secs, plus a histogram of alignment peaks.

## Entry 4 - Kaggle run, results (2026-12-24)

Deviations first. The run hit the 120 min deadline for both arms (`deadline hit` in both logs): main (location-sensitive attention) stopped at step 27,853, no-location ablation at step 26,860, 6,187 s each. Training set 1,158 real LJSpeech clips of at most 50 characters (not the 1,218 in the plan; the download stopped early), 364,609 parameters, single seed, no confidence intervals. Logs in `logs_kaggle/`, figures in `figures_kaggle/`, 6 Griffin-Lim wavs in `logs_kaggle/audio/`.

Result: attention alignment did NOT form in either arm, and the model overfits.

| arm | best val loss (step) | final val loss | final align_diag | final align_corr | free-running stop ratio |
|---|---|---|---|---|---|
| location-sensitive (paper) | 0.695 (1,800) | 1.093 | 0.331 | -0.129 | 0.94 |
| no location features | 0.692 (2,200) | 1.125 | 0.329 | -0.135 | 0.93 |

- Validation loss is lowest at step 1,800 to 2,200, then climbs while train loss keeps falling: overfitting on 1,158 clips. The final-step numbers above are worse than the best ones by about 0.4.
- `align_diag` ends at 0.33 against 0.27 for uniform attention, and `align_corr` stays negative (-0.13 at the end, -0.85 near the best step). A working diagonal would give corr near +1. So the attention is not following the text in order.
- Location features made no measurable difference (0.695 vs 0.692 best val, alignment metrics within 0.01). This run does not support the paper's claim that location-sensitive attention matters; it also does not refute it, since neither arm learned an alignment at all.
- Free-running stop ratio is 0.93 to 0.94, so the decoder stops a little early, not at the right length by following the text.
- The Griffin-Lim wavs are from a model that has not aligned. Treat them as a pipeline check (mel front end, vocoder inversion), not as speech quality.

What this does not show: that the architecture or the gradients are wrong (gradcheck passes, entry 2). It shows that 1,158 short clips, a 0.36M-parameter model and 2 h of CPU are not enough to get attention to align, which the paper itself needed days and 24 h of audio for. Next step if continued: more data, a larger clip budget, or guided-attention loss, none tried here.
